import asyncio
import hashlib
import json

import pytest

from aadd.config import Settings, load_settings
from aadd.external import ServiceError
from aadd.models import Assessment, Candidate, Change, ChangeUpdate, Extraction, ExtractionPlan, Generated, Project
from aadd.models import Refinement, Snapshot, SpecificationSearch, SpecSelection
from aadd.storage import Conflict, Store
from aadd.workflow import Workflow, choose, markdown_diff, update_changes


class FakeAI:
    def __init__(self):
        self.generated = []
        self.assessed = []
        self.fail_once = False
        self.closed = False

    async def close(self):
        self.closed = True

    async def extract(self, project):
        return Extraction(changes=[Change(summary='時間変更', before='1秒', after='2秒')])

    async def extraction_data(self, project):
        return {'project': project}

    async def plan_extraction(self, data):
        return ExtractionPlan(changes=(await self.extract(data['project'])).changes)

    async def assess(self, change, document):
        self.assessed.append((change.id, document.document_id))
        if self.fail_once and document.document_id == 'b':
            self.fail_once = False
            raise RuntimeError('unavailable')
        return Assessment(score=0.9 if document.document_id == 'a' else 0.6, model='decision')

    async def generate(self, changes, document, *, progress=None):
        self.generated.append([change.id for change in changes])
        return Generated(modified='# 仕様\n2秒\n', summary='時間変更', change_ids=[change.id for change in changes])


class FakeKB:
    def __init__(self):
        self.downloaded = []

    async def versioned_paths(self):
        return ['spec/upk/1.0000.001/a.md']

    async def search(self, change, *, selection=None):
        return [Candidate(document_id=key, file_path=f'{key}.md', title=key, max_score=0.8) for key in ['a', 'b']]

    async def download(self, candidate):
        self.downloaded.append(candidate.document_id)
        text = '# 仕様\n1秒\n'
        return Snapshot(document_id=candidate.document_id, file_path=candidate.file_path,
                        text=text, sha256=hashlib.sha256(text.encode()).hexdigest())


async def finish(engine):
    await asyncio.gather(*list(engine.tasks))


def searches(*queries):
    return [SpecificationSearch(query=query, question=f'{query}の既存仕様を確認') for query in queries]


class RefiningAI(FakeAI):
    def __init__(self):
        super().__init__()
        self.rounds = []

    async def plan_extraction(self, data):
        return ExtractionPlan(changes=[Change(summary='時間変更', after='2秒')], searches=searches('q1', 'q2'))

    async def search_query(self, item):
        return item.query

    async def mask_document(self, document):
        pass

    async def refine(self, data, draft, evidence):
        self.rounds.append([key for key, _, _ in evidence])
        step = len(self.rounds)
        return Refinement.model_validate({
            'changes': [{'summary': '時間変更', 'after': '2秒', 'before': f'{step}秒', 'evidence_ids': [evidence[-1][0]]}],
            'reviewed_evidence_ids': [evidence[0][0]],
            'searches': searches('q1', f'q{step * 2 + 1}', f'q{step * 2 + 2}'),
        })


class RefiningKB(FakeKB):
    def __init__(self):
        super().__init__()
        self.queries = []
        self.selections = []

    async def search_query(self, query, *, selection=None):
        self.queries.append(query)
        self.selections.append(selection)
        return [Candidate(document_id=key, file_path=f'{key}.md', title=key, max_score=0.8)
                for key in [query, 'shared']]

    async def search(self, change, *, selection=None):
        self.selections.append(selection)
        results = await super().search(change, selection=selection)
        return [*results, Candidate(document_id='q6', file_path='q6.md', title='q6', max_score=0.7)]


@pytest.mark.parametrize(('edit', 'evidence_score', 'target'), [
    (False, 0.8, 'q6'), (False, 0.5, 'a'), (False, None, 'a'), (True, 0.8, 'a'),
])
async def test_refinement_evidence_is_evaluated_before_search(tmp_path, capsys, edit, evidence_score, target):
    class EvidenceAI(RefiningAI):
        async def assess(self, change, document):
            if document.document_id != 'q6':
                return await super().assess(change, document)
            self.assessed.append((change.id, document.document_id))
            if evidence_score is None and len(self.assessed) == 1:
                raise ServiceError('根拠仕様の判断に失敗')
            return Assessment(score=evidence_score if evidence_score is not None else 0.5, model='decision')

    ai, kb = EvidenceAI(), RefiningKB()
    store = Store(tmp_path)
    selection = SpecSelection(version='latest', paths=['spec/upk/1.0000.001/a.md'])
    project = store.create(Project(title='Test', request='変更', spec_selection=selection))
    engine = Workflow(store, Settings(), ai, kb)
    run = await engine.start(project.id, 'extract', 0)
    await finish(engine)
    saved, result = store.find_run(run.id)
    assert saved.changes[0].before == '3秒'
    assert saved.changes[0].after == '2秒'
    assert kb.queries == ['q1', 'q2', 'q3', 'q4', 'q5', 'q6']
    assert kb.downloaded == kb.queries
    assert list(map(len, ai.rounds)) == [2, 4, 6]
    assert result.extraction_warnings and not result.documents and not result.candidates
    assert not ai.assessed
    change = saved.changes[0]
    assert [item.document_id for item in result.evidence_candidates[change.id]] == ['q6']
    confirmed = change.model_copy(update={'after': '4秒'}) if edit else change
    store.update(project.id, lambda item: update_changes(item, ChangeUpdate(revision=1, changes=[confirmed])))
    generation = await engine.start(project.id, 'generate', 2)
    await finish(engine)
    _, completed = store.find_run(generation.id)
    assert completed.status == 'completed'
    assert completed.selections == {change.id: target}
    assert list(completed.proposals) == [target]
    assessed = [document_id for _, document_id in ai.assessed]
    assert kb.downloaded.count('q6') == 2
    assert 'q1' not in assessed
    if target == 'q6':
        assert assessed == ['q6']
        assert not completed.candidates
        assert kb.selections == [selection] * 6
        assert any('要件整理の根拠候補の中で' in item for item in completed.progress)
    else:
        assert set(assessed) == {'q6', 'a', 'b'}
        assert assessed.count('q6') == (2 if evidence_score is None else 1)
        assert (assessed[0] == 'q6') is not edit
        assert bool(completed.evidence_candidates) is not edit
        assert kb.selections == [selection] * 7
        assert any('KB 検索に進みます' in item for item in completed.progress)
        if edit:
            assert any('抽出後に要件が編集されたため' in item for item in completed.progress)
        if evidence_score is None:
            assert any('根拠仕様の判断に失敗' in item and 'KB 検索' in item for item in completed.progress)
    logs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line['run_id'] for line in logs] == [run.id, generation.id]


@pytest.mark.parametrize(('rounds', 'per_round', 'total', 'expected'), [
    (4, 1, 8, [1, 2, 3, 4]),
    (4, 3, 5, [3, 5]),
])
async def test_requirement_refinement_obeys_toml_limits(tmp_path, monkeypatch, rounds, per_round, total, expected):
    config = tmp_path / 'config.toml'
    config.write_text(
        f'refinement_max_rounds = {rounds}\n'
        f'refinement_documents_per_round = {per_round}\n'
        f'refinement_max_documents = {total}\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('AADD_CONFIG', str(config))
    ai, kb = RefiningAI(), RefiningKB()
    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更'))
    engine = Workflow(store, load_settings(), ai, kb)
    run = await engine.start(project.id, 'extract', 0)
    await finish(engine)
    assert store.find_run(run.id)[1].status == 'completed'
    assert list(map(len, ai.rounds)) == expected
    assert len(kb.downloaded) == expected[-1]


async def test_requirement_refinement_without_kb_keeps_draft_with_warning(tmp_path):
    class UnavailableKB(RefiningKB):
        async def search_query(self, query, *, selection=None):
            raise ServiceError('KB offline')

    ai = RefiningAI()
    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更'))
    engine = Workflow(store, Settings(), ai, UnavailableKB())
    run = await engine.start(project.id, 'extract', 0)
    await finish(engine)
    saved, result = store.find_run(run.id)
    assert saved.changes[0].after == '2秒' and saved.changes[0].before is None
    assert result.status == 'completed' and any('失敗' in warning for warning in result.extraction_warnings)
    assert any('検索または検索語のマスクに失敗' in entry for entry in result.progress)
    assert any('探索終了：追加で確認できる既存仕様がありません' in entry for entry in result.progress)
    assert ai.rounds == []


@pytest.mark.parametrize(('error', 'reason'), [
    (ServiceError('仕様書の本文が空です。'), '仕様書の本文が空です。'),
    (ValueError('internal detail'), '処理に失敗しました（ValueError）。入力・設定を確認して再実行してください。'),
])
async def test_refinement_reports_download_failure_and_uses_remaining_documents(tmp_path, error, reason):
    warning = f'q1.md：取得できませんでした。{reason}'
    store = Store(tmp_path)

    class PartiallyAvailableKB(RefiningKB):
        async def download(self, candidate):
            if candidate.document_id == 'q1':
                raise error
            assert warning in store.find_run(run.id)[1].progress
            return await super().download(candidate)

    project = store.create(Project(title='Test', request='変更'))
    ai = RefiningAI()
    engine = Workflow(store, Settings(refinement_max_rounds=1), ai, PartiallyAvailableKB())
    run = await engine.start(project.id, 'extract', 0)
    await finish(engine)
    _, result = store.find_run(run.id)
    assert result.status == 'completed'
    assert warning in result.extraction_warnings
    assert 'q2.md：整理の根拠に採用' in result.progress
    assert all('internal detail' not in entry for entry in result.progress + result.extraction_warnings)


async def test_extraction_progress_exposes_draft_and_file_before_refinement_finishes(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    class WaitingAI(RefiningAI):
        async def plan_extraction(self, data):
            _, active = store.find_run(run.id)
            assert active.stage == 'extracting'
            assert active.progress[-1] == '要件を抽出中 (LLM への問い合わせ)'
            return await super().plan_extraction(data)

        async def refine(self, data, draft, evidence):
            started.set()
            await release.wait()
            return Refinement.model_validate({
                'changes': [{'summary': '時間変更', 'before': '1秒', 'after': '2秒', 'evidence_ids': ['kb_1']}],
                'search_reason': '現行仕様で変更前の秒数を確認できた',
            })

    class CheckingKB(RefiningKB):
        async def search_query(self, query, *, selection=None):
            _, active = store.find_run(run.id)
            assert active.stage == 'searching_requirements'
            assert active.progress[-1] == 'ナレッジベースで既存仕様を検索中'
            return await super().search_query(query)

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='確定済み')]))
    engine = Workflow(store, Settings(), WaitingAI(), CheckingKB())
    run = await engine.start(project.id, 'extract', 0)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        saved, active = store.find_run(run.id)
        assert active.status == 'running'
        assert saved.changes[0].summary == '確定済み'
        assert active.extraction_draft[0].after == '2秒'
        assert any('追加探索が必要：q1の既存仕様を確認' in entry for entry in active.progress)
        assert '既存仕様を照合中：q1.md / q2.md' in active.progress
    finally:
        release.set()
        await finish(engine)
    saved, completed = store.find_run(run.id)
    assert saved.changes[0].before == '1秒'
    assert completed.extraction_draft is None
    assert 'q1.md：整理の根拠に採用' in completed.progress
    assert 'q2.md：根拠には使われなかった' in completed.progress
    assert '追加探索なし' in completed.progress[-1]
    assert '現行仕様で変更前の秒数を確認できた' in completed.progress[-1]


async def test_empty_scope_extraction_completes_but_cannot_generate(tmp_path):
    class EmptyAI(FakeAI):
        async def extract(self, project):
            return Extraction(changes=[])

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='他のユニット内部の変更'))
    engine = Workflow(store, Settings(), EmptyAI(), FakeKB())
    run = await engine.start(project.id, 'extract', 0)
    await finish(engine)
    updated = store.get(project.id)
    assert updated.changes == [] and updated.revision == 1
    assert store.find_run(run.id)[1].status == 'completed'
    with pytest.raises(ValueError, match='要件を抽出・確認'):
        await engine.start(project.id, 'generate', 1)
    with pytest.raises(ValueError):
        ChangeUpdate(revision=1, changes=[])


async def test_extract_and_generate_grouped(tmp_path):
    store = Store(tmp_path)
    ai, kb = FakeAI(), FakeKB()
    engine = Workflow(store, Settings(), ai, kb)
    project = store.create(Project(title='Test', request='変更'))
    await engine.start(project.id, 'extract', 0)
    await finish(engine)
    project = store.get(project.id)
    assert project.revision == 1
    assert project.changes[0].after == '2秒'
    project.changes.append(Change(summary='関連変更', after='表示を更新する'))
    store.update(project.id, lambda current: setattr(current, 'changes', project.changes))
    run = await engine.start(project.id, 'generate', 1)
    await finish(engine)
    _, completed = store.find_run(run.id)
    assert completed.status == 'completed'
    assert len(completed.proposals) == 1
    assert len(ai.generated[0]) == 2
    assert kb.downloaded == ['a', 'b']
    proposal = completed.proposals['a']
    assert '-1秒' in proposal.diff and '+2秒' in proposal.diff
    assert proposal.original == completed.documents['a'].text


async def test_partial_assessment_stops_generation_then_resumes(tmp_path):
    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='変更', after='2秒')]))
    ai = FakeAI()
    ai.fail_once = True
    engine = Workflow(store, Settings(), ai, FakeKB())
    run = await engine.start(project.id, 'generate', 0)
    await finish(engine)
    _, partial = store.find_run(run.id)
    assert partial.status == 'review'
    assert not partial.proposals and not ai.generated
    await engine.retry(run.id)
    await finish(engine)
    assert store.find_run(run.id)[1].status == 'completed'
    assert ai.assessed.count((project.changes[0].id, 'a')) == 1


async def test_no_candidates_requires_review(tmp_path):
    class EmptyKB(FakeKB):
        async def search(self, change, *, selection=None):
            return []

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='変更', after='2秒')]))
    engine = Workflow(store, Settings(), FakeAI(), EmptyKB())
    run = await engine.start(project.id, 'generate', 0)
    await finish(engine)
    _, result = store.find_run(run.id)
    assert result.status == 'review'
    assert not result.proposals
    assert '検索候補なし。自動で追加探索せず' in result.progress[-1]


async def test_generation_progress_exposes_pending_and_completed_assessments(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    class WaitingAI(FakeAI):
        async def assess(self, change, document):
            if document.document_id == 'b':
                started.set()
                await release.wait()
            return await super().assess(change, document)

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='時間変更', after='2秒')]))
    engine = Workflow(store, Settings(concurrency=1, necessity_threshold=0.6), WaitingAI(), FakeKB())
    run = await engine.start(project.id, 'generate', 0)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        _, active = store.find_run(run.id)
        assert active.status == 'running'
        assert active.active_steps == {'b': '判断モデルに問い合わせ中 (b.md)'}
        assert '判断モデルに問い合わせ中 (b.md)' in active.progress
        assert any('a.md：decision の修正必要性 0.9' in entry for entry in active.progress)
    finally:
        release.set()
        await finish(engine)
    _, completed = store.find_run(run.id)
    assert not completed.active_steps
    assert any('b.md：decision の修正必要性 0.6（0〜1、しきい値 0.6 以下・選定対象外）' in entry
               for entry in completed.progress)
    assert any('a.md を選定。KB 検索候補の中で必要性の最高値 0.9 がしきい値 0.6 を超えたため、追加探索せず' in entry
               for entry in completed.progress)
    assert completed.progress[-1] == '修正案を生成中：生成を準備中 (a.md)'


async def test_generation_progress_distinguishes_concurrent_download_and_assessment(tmp_path):
    downloading, assessing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class WaitingKB(FakeKB):
        async def search(self, change, *, selection=None):
            _, active = store.find_run(run.id)
            assert active.stage == 'searching'
            assert active.progress[-1] == 'ナレッジベースで修正対象の仕様書を検索中'
            return await super().search(change)

        async def download(self, candidate):
            if candidate.document_id == 'a':
                downloading.set()
                await release.wait()
            return await super().download(candidate)

    class WaitingAI(FakeAI):
        async def assess(self, change, document):
            if document.document_id == 'b':
                assessing.set()
                await release.wait()
            return await super().assess(change, document)

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='時間変更', after='2秒')]))
    engine = Workflow(store, Settings(concurrency=2), WaitingAI(), WaitingKB())
    run = await engine.start(project.id, 'generate', 0)
    try:
        await asyncio.wait_for(asyncio.gather(downloading.wait(), assessing.wait()), timeout=5)
        assert store.find_run(run.id)[1].active_steps == {
            'a': 'ナレッジベースから仕様書を取得中 (a.md)',
            'b': '判断モデルに問い合わせ中 (b.md)',
        }
    finally:
        release.set()
        await finish(engine)
    assert store.find_run(run.id)[1].status == 'completed'


@pytest.mark.parametrize('fail', [False, True])
async def test_generation_substeps_are_saved_while_running_and_cleared_on_exit(tmp_path, fail):
    class ProgressAI(FakeAI):
        async def generate(self, changes, document, *, progress=None):
            for step in range(1, 7):
                message = f'{step}/6 工程'
                await progress(message)
                active = store.find_run(run.id)[1]
                expected = f'修正案を生成中：{message} (a.md)'
                assert active.status == 'running' and active.stage == 'generating'
                assert active.active_steps == {'a': expected}
                assert active.progress[-1] == expected
                if fail and step == 4:
                    raise ServiceError('生成APIとの通信に失敗しました。')
            return await super().generate(changes, document, progress=progress)

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='時間変更', after='2秒')]))
    engine = Workflow(store, Settings(), ProgressAI(), FakeKB())
    run = await engine.start(project.id, 'generate', 0)
    await finish(engine)
    completed = store.find_run(run.id)[1]
    assert completed.status == ('review' if fail else 'completed')
    assert not completed.active_steps
    assert bool(completed.proposals) is not fail
    assert completed.progress[-1] == f'修正案を生成中：{4 if fail else 6}/6 工程 (a.md)'
    if fail:
        assert any('生成APIとの通信に失敗しました。' in issue for issue in completed.issues)


def test_tie_break_and_unnecessary():
    candidates = [Candidate(document_id=key, file_path=f'{key}.md', title=key, max_score=0.8) for key in ['b', 'a']]
    assessments = {key: Assessment(score=0.8, model='decision') for key in ['b', 'a']}
    assert choose(candidates, assessments, 0.5) == 'a'
    assert choose(candidates, assessments, 0.8) is None


def test_revision_and_change_ids():
    project = Project(title='Test', request='変更')
    update_changes(project, ChangeUpdate(revision=0, changes=[Change(summary='新変更')]))
    assert project.revision == 1
    with pytest.raises(Conflict):
        update_changes(project, ChangeUpdate(revision=0, changes=[Change(summary='古い変更')]))
    with pytest.raises(ValueError):
        ChangeUpdate(revision=1, changes=[Change(id='same', summary='a'), Change(id='same', summary='b')])


def test_diff_handles_missing_newline():
    diff = markdown_diff('old', 'new', 'a.md')
    assert '-old\n\\ No newline at end of file\n+new\n' in diff


def test_xlsx_specification_diff_targets_converted_markdown():
    diff = markdown_diff('| 変更前 |\n', '| 変更後 |\n', '仕様/機能.XLSX')
    assert diff.startswith('--- a/仕様/機能.md\n+++ b/仕様/機能.md\n')
    assert '-| 変更前 |\n+| 変更後 |\n' in diff


async def test_restart_and_stale_retry(tmp_path):
    class BrokenAI(FakeAI):
        async def extract(self, project):
            raise RuntimeError('secret token')

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更'))
    engine = Workflow(store, Settings(), BrokenAI(), FakeKB())
    run = await engine.start(project.id, 'extract', 0)
    await finish(engine)
    assert 'secret token' not in str(store.find_run(run.id)[1].issues)
    restarted = Workflow(Store(tmp_path), Settings(), FakeAI(), FakeKB())
    await restarted.retry(run.id)
    await finish(restarted)
    assert restarted.store.get(project.id).changes
    with pytest.raises(Conflict):
        await restarted.retry(run.id)


async def test_retry_regenerates_proposal_when_new_change_joins_document(tmp_path):
    class PartialAI(FakeAI):
        block_second = True

        async def assess(self, change, document):
            if change.id == 'second' and self.block_second:
                raise RuntimeError('unavailable')
            return await super().assess(change, document)

    store = Store(tmp_path)
    changes = [Change(id='first', summary='変更1', after='2秒'), Change(id='second', summary='変更2', after='3秒')]
    project = store.create(Project(title='Test', request='変更', changes=changes))
    ai = PartialAI()
    engine = Workflow(store, Settings(), ai, FakeKB())
    run = await engine.start(project.id, 'generate', 0)
    await finish(engine)
    assert store.find_run(run.id)[1].proposals['a'].change_ids == ['first']
    ai.block_second = False
    await engine.retry(run.id)
    await finish(engine)
    assert store.find_run(run.id)[1].proposals['a'].change_ids == ['first', 'second']
    assert len(ai.generated) == 2


@pytest.mark.parametrize('mode', ['unchanged', 'missing_id', 'duplicate_id'])
async def test_invalid_proposal_requires_review(tmp_path, mode):
    class InvalidAI(FakeAI):
        async def generate(self, changes, document, *, progress=None):
            ids = [change.id for change in changes]
            modified = document.text if mode == 'unchanged' else '# changed'
            ids = ['wrong'] if mode == 'missing_id' else ids * 2 if mode == 'duplicate_id' else ids
            return Generated(modified=modified, summary='変更', change_ids=ids)

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='変更', after='2秒')]))
    engine = Workflow(store, Settings(), InvalidAI(), FakeKB())
    run = await engine.start(project.id, 'generate', 0)
    await finish(engine)
    completed = store.find_run(run.id)[1]
    assert completed.status == 'review'
    assert not completed.proposals


async def test_cancel_and_restart_preserves_checkpoint(tmp_path):
    class WaitingAI(FakeAI):
        async def assess(self, change, document):
            await asyncio.Event().wait()

    store = Store(tmp_path)
    project = store.create(Project(title='Test', request='変更', changes=[Change(summary='変更', after='2秒')]))
    engine = Workflow(store, Settings(), WaitingAI(), FakeKB())
    run = await engine.start(project.id, 'generate', 0)
    while not store.find_run(run.id)[1].documents:
        await asyncio.sleep(0)
    with pytest.raises(Conflict):
        await engine.start(project.id, 'generate', 0)
    await engine.close()
    assert engine.ai.closed
    assert store.find_run(run.id)[1].status == 'interrupted'
    restarted = Workflow(Store(tmp_path), Settings(), FakeAI(), FakeKB())
    await restarted.retry(run.id)
    await finish(restarted)
    assert restarted.store.find_run(run.id)[1].status == 'completed'


async def test_close_waits_for_tasks_before_releasing_ai(tmp_path):
    class ClosingAI(FakeAI):
        async def close(self):
            assert stopped.is_set()
            await super().close()

    started, stopped = asyncio.Event(), asyncio.Event()

    async def operation():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            stopped.set()

    ai = ClosingAI()
    engine = Workflow(Store(tmp_path), Settings(), ai, FakeKB())
    task = asyncio.create_task(operation())
    engine.tasks.add(task)
    await started.wait()
    await engine.close()
    assert task.cancelled()
    assert ai.closed
