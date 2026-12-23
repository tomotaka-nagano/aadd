import asyncio
from collections import defaultdict
from difflib import unified_diff
from pathlib import PurePosixPath
import unicodedata

from aadd.ai import AI, DocumentMasks, document_masks
from aadd.config import Settings
from aadd.external import ServiceError
from aadd.knowledge_base import KnowledgeBase
from aadd.models import Assessment, Candidate, Change, ChangeUpdate, ExtractionPlan, Project, Proposal, Refinement, Run
from aadd.models import identifier
from aadd.storage import Conflict, Store, editable, finish_write
from aadd.usage import RunUsage, run_usage


MAX_QUERIES_PER_ROUND = 2


def get_run(project: Project, run_id: str) -> Run:
    return next(run for run in project.runs if run.id == run_id)


def markdown_diff(original: str, modified: str, path: str) -> str:
    if PurePosixPath(path).suffix.lower() == '.xlsx':
        path = str(PurePosixPath(path).with_suffix('.md'))
    lines = unified_diff(original.splitlines(keepends=True), modified.splitlines(keepends=True),
                         fromfile=f'a/{path}', tofile=f'b/{path}')
    return ''.join(line if line.endswith('\n') else line + '\n\\ No newline at end of file\n' for line in lines)


def update_changes(project: Project, update: ChangeUpdate) -> None:
    editable(project)
    if project.revision != update.revision:
        raise Conflict('別の画面で変更されています。案件を再読込みしてください。')
    project.changes = update.changes
    project.revision += 1


def begin_run(project: Project, kind: str, revision: int) -> Run:
    editable(project)
    if revision != project.revision:
        raise Conflict('古い版です。案件を再読込みしてください。')
    run = Run(kind=kind, revision=revision, changes=[item.model_copy(deep=True) for item in project.changes])
    if kind == 'generate':
        prepare_generation(project, run)
    project.runs.append(run)
    return run


def prepare_generation(project: Project, run: Run) -> None:
    if not run.changes:
        raise ValueError('要件を抽出・確認してください。')
    ready = []
    for change in run.changes:
        if reasons := change.hold_reasons():
            run.held_requirements.append(f'「{change.summary}」：{" / ".join(reasons)}')
        else:
            ready.append(change)
    if not ready:
        raise ValueError('修正案を作成できる要件がありません。変更後の仕様と必須の質問を確認してください。')
    run.changes = ready
    run.evidence_candidates = matching_evidence(project, ready)


def latest_extraction(project: Project) -> Run | None:
    return next((run for run in reversed(project.runs) if run.kind == 'extract' and run.status == 'completed'), None)


def matching_evidence(project: Project, changes: list[Change]) -> dict[str, list[Candidate]]:
    extraction = latest_extraction(project)
    if extraction is None:
        return {}
    original = {change.id: change for change in extraction.changes}
    return {change.id: extraction.evidence_candidates[change.id] for change in changes
            if change.id in extraction.evidence_candidates and original.get(change.id) == change}


def choose(candidates, assessments, threshold: float) -> str | None:
    ordered = sorted(candidates, key=lambda item: (
        -assessments[item.document_id].score, -item.max_score, item.document_id,
    ))
    if ordered and assessments[ordered[0].document_id].score > threshold:
        return ordered[0].document_id
    return None


class Workflow:
    def __init__(self, store: Store, settings: Settings, ai=None, kb=None):
        self.store = store
        self.settings = settings
        self.ai = ai or AI(settings)
        self.kb = kb or KnowledgeBase(settings)
        self.tasks: set[asyncio.Task] = set()
        self.write_lock = asyncio.Lock()
        self.semaphore = asyncio.Semaphore(settings.concurrency)

    async def start(self, project_id: str, kind: str, revision: int) -> Run:
        project = await asyncio.to_thread(self.store.update, project_id,
                                          lambda item: begin_run(item, kind, revision))
        run = project.runs[-1]
        self.launch(project, run)
        return run

    def launch(self, project: Project, run: Run) -> None:
        task = asyncio.create_task(self.execute(project, run))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def checkpoint(self, project: Project, run: Run) -> None:
        async with self.write_lock:
            snapshot = run.model_copy(deep=True)

            def save(current):
                index = next(index for index, item in enumerate(current.runs) if item.id == run.id)
                current.runs[index] = snapshot

            await finish_write(self.store.update, project.id, save)

    async def stage(self, project: Project, run: Run, stage: str) -> None:
        run.stage = stage
        await self.checkpoint(project, run)

    async def report(self, project: Project, run: Run, message: str) -> None:
        run.progress.append(message)
        await self.checkpoint(project, run)

    async def document_step(self, project: Project, run: Run, document_id: str, message: str) -> None:
        run.active_steps[document_id] = message
        await self.report(project, run, message)

    async def report_draft(self, project: Project, run: Run, draft: ExtractionPlan, heading: str) -> None:
        run.extraction_draft = draft.changes
        questions = ' / '.join(item.question for item in draft.searches)
        decision = f'追加探索が必要：{questions}' if questions else '追加探索なし：確認すべき点が提案されませんでした。'
        reason = f'\n整理時の根拠：{draft.search_reason}' if draft.search_reason else ''
        await self.report(project, run, f'{heading}：{len(draft.changes)} 件\n{decision}{reason}')

    async def execute(self, project: Project, run: Run) -> None:
        usage = RunUsage()
        usage_token = run_usage.set(usage)
        mask_token = document_masks.set(DocumentMasks())
        try:
            try:
                if run.kind == 'extract':
                    await self.extract(project, run)
                else:
                    await self.generate(project, run)
            except asyncio.CancelledError:
                if run.status != 'completed':
                    run.status, run.issues = 'interrupted', ['処理が中断しました。再実行できます。']
            except Exception as error:
                run.status, run.issues = 'failed', [self.error_message(error)]
            run.active_steps.clear()
            await self.checkpoint(project, run)
        finally:
            document_masks.reset(mask_token)
            run_usage.reset(usage_token)
            if run.status == 'running':
                run.status = 'interrupted'
            usage.emit(run.id, run.kind, run.status, run.attempt)

    @staticmethod
    def error_message(error: Exception) -> str:
        if isinstance(error, ServiceError):
            return str(error)
        return f'処理に失敗しました（{type(error).__name__}）。入力・設定を確認して再実行してください。'

    async def extract(self, project: Project, run: Run) -> None:
        await self.stage(project, run, 'preparing_extraction')
        data = await self.ai.extraction_data(project)
        run.stage = 'extracting'
        await self.report(project, run, '要件を抽出中 (LLM への問い合わせ)')
        draft = await self.ai.plan_extraction(data)
        await self.report_draft(project, run, draft, '初稿を作成')
        references: dict[str, Candidate] = {}
        if draft.searches:
            draft, references = await self.refine_extraction(project, run, data, draft)
        self.record_extraction(run, draft, references)
        await self.complete_extraction(project, run)

    @staticmethod
    def record_extraction(run: Run, draft: ExtractionPlan, references: dict[str, Candidate]) -> None:
        run.changes = [Change.model_validate({**item.model_dump(exclude={'evidence_ids'}), 'id': identifier()})
                       for item in draft.changes]
        if isinstance(draft, Refinement):
            for change, item in zip(run.changes, draft.changes, strict=True):
                candidates = {references[key].document_id: references[key] for key in item.evidence_ids}
                if candidates:
                    run.evidence_candidates[change.id] = list(candidates.values())

    async def complete_extraction(self, project: Project, run: Run) -> None:
        revision = project.revision + 1

        def apply(current):
            current.changes, current.revision = run.changes, revision
            saved = get_run(current, run.id)
            saved.changes, saved.revision = current.changes, current.revision
            saved.status, saved.stage = 'completed', 'awaiting_confirmation'
            saved.evidence_candidates = run.evidence_candidates
            saved.extraction_warnings = run.extraction_warnings
            saved.extraction_draft = None

        try:
            await finish_write(self.store.update, project.id, apply)
        except asyncio.CancelledError:
            run.revision = revision
            run.status, run.stage = 'completed', 'awaiting_confirmation'
            run.extraction_draft = None
            raise
        run.revision = revision
        run.status, run.stage = 'completed', 'awaiting_confirmation'
        run.extraction_draft = None

    async def refinement_candidates(self, project: Project, run: Run, searches, seen_queries: set[str],
                                    warnings: list[str]):
        queries = 0
        results = []
        for item in searches:
            key = unicodedata.normalize('NFKC', ' '.join(item.query.split())).casefold()
            if key in seen_queries:
                continue
            seen_queries.add(key)
            queries += 1
            await self.stage(project, run, 'checking_search_query')
            try:
                query = await self.ai.search_query(item)
                if not query:
                    warnings.append('マスクで検出した語や伏せ字を含むなど、安全に送信できない検索語がありました。')
                else:
                    run.stage = 'searching_requirements'
                    await self.report(project, run, 'ナレッジベースで既存仕様を検索中')
                    documents = await self.kb.search_query(query, selection=project.spec_selection)
                    if not documents:
                        warnings.append('検索に一致する既存仕様が見つかりませんでした。')
                    results.append([(candidate, query) for candidate in documents])
            except (ServiceError, ValueError):
                warnings.append('仕様検索または検索語のマスクに失敗しました。')
            if queries == MAX_QUERIES_PER_ROUND:
                break
        candidates = {}
        for index in range(max(map(len, results), default=0)):
            for result in results:
                if index < len(result):
                    candidate, query = result[index]
                    candidates.setdefault(candidate.document_id, (candidate, query))
        return candidates

    async def refinement_downloads(self, project: Project, run: Run, candidates, attempted: set[str],
                                   warnings: list[str]):
        evidence = []
        limit = min(self.settings.refinement_max_documents, len(attempted) +
                    self.settings.refinement_documents_per_round)
        for document_id, (candidate, query) in candidates.items():
            if len(attempted) >= limit:
                break
            if document_id in attempted:
                continue
            attempted.add(document_id)
            run.stage = 'fetching_requirements'
            await self.report(project, run, f'{candidate.file_path}：取得・マスク中')
            try:
                async with self.semaphore:
                    document = await self.kb.download(candidate)
            except ValueError as error:
                message = f'{candidate.file_path}：取得できませんでした。{self.error_message(error)}'
                await self.refinement_warning(project, run, warnings, message)
                continue
            try:
                await self.ai.mask_document(document)
            except ServiceError:
                await self.refinement_warning(project, run, warnings, f'{document.file_path}：マスクに失敗したため推敲対象外。')
                continue
            evidence.append((f'kb_{len(attempted)}', document, query))
        return evidence

    async def refinement_warning(self, project: Project, run: Run, warnings: list[str], message: str) -> None:
        warnings.append(message)
        await self.report(project, run, message)

    async def refine_extraction(self, project: Project, run: Run, data, draft):
        seen_queries, attempted = set(), set()
        evidence, warnings = [], []
        references: dict[str, Candidate] = {}
        for _ in range(self.settings.refinement_max_rounds):
            warning_count = len(warnings)
            candidates = await self.refinement_candidates(project, run, draft.searches, seen_queries, warnings)
            run.progress.extend(dict.fromkeys(warnings[warning_count:]))
            found = await self.refinement_downloads(project, run, candidates, attempted, warnings)
            if not found:
                await self.refinement_warning(project, run, warnings, '探索終了：追加で確認できる既存仕様がありませんでした。')
                break
            evidence.extend(found)
            references.update((key, candidates[document.document_id][0]) for key, document, _ in found)
            paths = ' / '.join(document.file_path for _, document, _ in evidence)
            run.progress.append(f'既存仕様を照合中：{paths}')
            await self.stage(project, run, 'refining_requirements')
            try:
                refined = await self.ai.refine(data, draft, evidence)
            except ServiceError:
                message = '探索終了：仕様のマスクまたは推敲に失敗しました。最後に得られた整理結果を表示します。'
                await self.refinement_warning(project, run, warnings, message)
                break
            reviewed = set(refined.reviewed_evidence_ids)
            reviewed.update(key for change in refined.changes for key in change.evidence_ids)
            for key, doc, _ in evidence:
                decision = '整理の根拠に採用' if key in reviewed else '根拠には使われなかった'
                run.progress.append(f'{doc.file_path}：{decision}')
            if not reviewed:
                if not refined.searches:
                    message = '探索終了：確認事項の根拠となる仕様の記載を特定できなかったため、暫定案を維持。'
                    await self.refinement_warning(project, run, warnings, message)
                    break
                draft = draft.model_copy(update={'searches': refined.searches, 'search_reason': refined.search_reason})
                await self.report_draft(project, run, draft, '根拠が特定できなかったため暫定案を維持')
            else:
                draft = refined
                await self.report_draft(project, run, draft, '既存仕様を踏まえて整理案を更新')
                if not draft.searches:
                    break
            if len(attempted) >= self.settings.refinement_max_documents:
                message = '探索終了：仕様書の取得上限に達し、追加の確認ができませんでした。'
                await self.refinement_warning(project, run, warnings, message)
                break
        else:
            message = '探索終了：検索と推敲の上限に達し、追加の確認ができませんでした。'
            await self.refinement_warning(project, run, warnings, message)
        if draft.searches:
            warnings.extend(f'未確認：{item.question}' for item in draft.searches)
        run.extraction_warnings = list(dict.fromkeys(warnings))
        return draft, references

    async def generate(self, project: Project, run: Run) -> None:
        for change in run.changes:
            await self.evaluate_change(project, run, change)
        groups = defaultdict(list)
        for change in run.changes:
            if change.id in run.selections:
                groups[run.selections[change.id]].append(change)
        for document_id, changes in groups.items():
            previous = run.proposals.get(document_id)
            if previous is None or set(previous.change_ids) != {change.id for change in changes}:
                run.proposals.pop(document_id, None)
                await self.propose(project, run, document_id, changes)
        run.status, run.stage = ('review' if run.issues else 'completed'), 'finished'

    async def evaluate_change(self, project: Project, run: Run, change: Change) -> None:
        if change.id in run.selections:
            return
        try:
            run.progress.append(f'「{change.summary}」の対象仕様書を検索・確認')
            if change.id not in run.candidates:
                if await self.select_from_evidence(project, run, change):
                    return
                run.stage = 'searching'
                await self.report(project, run, 'ナレッジベースで修正対象の仕様書を検索中')
                run.candidates[change.id] = await self.kb.search(change, selection=project.spec_selection)
                await self.checkpoint(project, run)
            await self.evaluate_candidates(project, run, change)
        except Exception as error:
            message = f'{change.summary}: {self.error_message(error)}'
            run.issues.append(message)
            await self.report(project, run, f'{message}　自動で追加探索せず、確認が必要です。')

    async def select_from_evidence(self, project: Project, run: Run, change: Change) -> bool:
        candidates = run.evidence_candidates.get(change.id)
        if not candidates:
            extraction = latest_extraction(project)
            reason = ('抽出後に要件が編集された' if extraction and change.id in extraction.evidence_candidates
                      else '引き継げる整理根拠がない')
            await self.report(project, run, f'「{change.summary}」：{reason}ため、KB 検索に進みます。')
            return False
        await self.report(project, run, f'「{change.summary}」：要件整理の根拠仕様書を先に評価します。')
        try:
            selected = await self.assess_and_choose(project, run, change, candidates)
        except ServiceError as error:
            reason = str(error)
        else:
            if selected:
                await self.report_selection(project, run, change, selected, '要件整理の根拠候補の中で')
                return True
            reason = '整理根拠の修正必要性がしきい値以下'
        await self.report(project, run, f'「{change.summary}」：{reason}。KB 検索に進みます。')
        return False

    async def assess_and_choose(self, project: Project, run: Run, change: Change,
                                candidates: list[Candidate]) -> str | None:
        run.assessments.setdefault(change.id, {})
        await self.stage(project, run, 'assessing')
        results = await asyncio.gather(*(self.evaluate_one(project, run, change, item) for item in candidates),
                                       return_exceptions=True)
        if any(isinstance(result, BaseException) for result in results):
            failures = [self.error_message(result) for result in results if isinstance(result, Exception)]
            raise ServiceError('候補の評価が不完了です。' + ' / '.join(dict.fromkeys(failures)))
        return choose(candidates, run.assessments[change.id], self.settings.necessity_threshold)

    async def evaluate_candidates(self, project: Project, run: Run, change: Change) -> None:
        candidates = run.candidates[change.id]
        selected = await self.assess_and_choose(project, run, change, candidates)
        if selected:
            await self.report_selection(project, run, change, selected, 'KB 検索候補の中で')
            return
        threshold = self.settings.necessity_threshold
        assessments = run.assessments[change.id]
        best = max((assessments[item.document_id].score for item in candidates), default=None)
        reason = f'必要性の最高値 {best} がしきい値 {threshold} 以下' if best is not None else '検索候補なし'
        run.issues.append(f'{change.summary}: {reason}。入力や検索範囲を確認してください。')
        message = f'「{change.summary}」：{reason}。自動で追加探索せず、入力や検索範囲の確認が必要です。'
        await self.report(project, run, message)

    async def report_selection(self, project: Project, run: Run, change: Change, selected: str, source: str) -> None:
        run.selections[change.id] = selected
        path = run.documents[selected].file_path
        score = run.assessments[change.id][selected].score
        message = (f'「{change.summary}」：{path} を選定。{source}必要性の最高値 {score} が'
                   f'しきい値 {self.settings.necessity_threshold} を超えたため、追加探索せず修正案を作成します。')
        await self.report(project, run, message)

    async def evaluate_one(self, project: Project, run: Run, change, candidate) -> None:
        async with self.semaphore:
            document_id = candidate.document_id
            if document_id in run.assessments[change.id]:
                return
            path = candidate.file_path
            try:
                assessment = await self.assess_candidate(project, run, change, candidate)
            except Exception as error:
                await self.report(project, run, f'{path}：判断未完了。{self.error_message(error)}')
                raise
            run.assessments[change.id][document_id] = assessment
            threshold = self.settings.necessity_threshold
            comparison = '超過' if assessment.score > threshold else '以下・選定対象外'
            await self.report(project, run, f'{path}：{assessment.model} の修正必要性 {assessment.score}'
                              f'（0〜1、しきい値 {threshold} {comparison}）')

    async def assess_candidate(self, project: Project, run: Run, change: Change, candidate: Candidate) -> Assessment:
        document_id, path = candidate.document_id, candidate.file_path
        try:
            if document_id not in run.documents:
                await self.document_step(project, run, document_id, f'ナレッジベースから仕様書を取得中 ({path})')
                run.documents[document_id] = await self.kb.download(candidate)
            await self.document_step(project, run, document_id, f'判断モデルに問い合わせ中 ({path})')
            return await self.ai.assess(change, run.documents[document_id])
        finally:
            run.active_steps.pop(document_id, None)

    async def propose(self, project: Project, run: Run, document_id: str, changes) -> None:
        document = run.documents[document_id]
        run.stage = 'generating'

        async def progress(message: str) -> None:
            await self.document_step(project, run, document_id, f'修正案を生成中：{message} ({document.file_path})')

        await progress('生成を準備中')
        try:
            generated = await self.ai.generate(changes, document, progress=progress)
            expected = {change.id for change in changes}
            if set(generated.change_ids) != expected or len(generated.change_ids) != len(expected):
                raise ServiceError('修正案の変更IDに欠落・重複があります。')
            if generated.modified == document.text:
                raise ServiceError('修正案が原文と同一です。')
            run.proposals[document_id] = Proposal(**generated.model_dump(), document_id=document_id,
                                                  file_path=document.file_path, original=document.text,
                                                  diff=markdown_diff(document.text, generated.modified,
                                                                     document.file_path))
        except Exception as error:
            run.issues.append(f'{document.file_path}: {self.error_message(error)}')
        finally:
            run.active_steps.pop(document_id, None)
        await self.checkpoint(project, run)

    async def retry(self, run_id: str) -> Run:
        project, previous = await asyncio.to_thread(self.store.find_run, run_id)

        def reset(current):
            editable(current)
            run = get_run(current, run_id)
            if run.status not in {'failed', 'review', 'interrupted'} or run.revision != current.revision:
                raise Conflict('この実行は再開できません。最新の変更から新しく実行してください。')
            run.status, run.stage, run.issues = 'running', 'queued', []
            run.active_steps.clear()
            run.attempt += 1
            run.extraction_warnings = []
            if run.kind == 'extract':
                run.extraction_draft = None
                run.evidence_candidates.clear()
                run.progress = []
            else:
                run.progress.append(f'再実行（{run.attempt} 回目）：取得・判断済みの結果を再利用します。')
            run.candidates = {key: value for key, value in run.candidates.items() if value}

        project = await asyncio.to_thread(self.store.update, project.id, reset)
        run = get_run(project, previous.id)
        self.launch(project, run)
        return run

    async def close(self) -> None:
        pending = list(self.tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await self.ai.close()
