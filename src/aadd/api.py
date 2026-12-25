import asyncio
from hashlib import sha256
from pathlib import Path
import shutil
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, StrictBool
from starlette.datastructures import UploadFile

from aadd.attachments import extract
from aadd.external import ServiceError
from aadd.models import ChangeUpdate, MaskPreview, Project, RequirementChatReply, RequirementChatRequest, RunRequest
from aadd.spec_versions import VersionCatalog, cache_key
from aadd.storage import Conflict, editable, finish_write
from aadd.workflow import update_changes


router = APIRouter(prefix='/api')


def services(request: Request):
    return request.app.state.store, request.app.state.workflow


@router.post('/browser-id', status_code=201)
def issue_browser_id():
    return {'id': str(uuid4())}


def browser_digest(request: Request) -> str:
    value = request.headers.get('X-AADD-Browser-ID', '')
    try:
        browser_id = UUID(value)
    except ValueError as error:
        raise HTTPException(401, 'ブラウザー ID が無効か未設定です。') from error
    if browser_id.version != 4 or value != str(browser_id):
        raise HTTPException(401, 'ブラウザー ID が無効です。')
    return sha256(browser_id.bytes).hexdigest()


def require_project_access(request: Request, project_id: str, *, write: bool = False) -> tuple[bool, bool]:
    digest = browser_digest(request)
    owner, is_public = services(request)[0].project_access(project_id)
    is_owner = owner == digest
    if not (is_owner or is_public):
        raise KeyError('案件が見つかりません。')
    if write and not is_owner:
        raise HTTPException(403, 'この案件を操作できるのは作成者だけです。')
    return is_owner, is_public


def project_data(project: Project, is_owner: bool, is_public: bool):
    return {**project.model_dump(mode='json'), 'is_owner': is_owner, 'is_public': is_public}


class VisibilityUpdate(BaseModel):
    is_public: StrictBool


@router.get('/health')
def health(request: Request):
    return {'status': 'ok', 'ai_configured': request.app.state.settings.ai_config.is_file()}


def version_options(catalog: VersionCatalog | None):
    return {'versions': catalog.versions() if catalog else [], 'fetched_at': catalog.fetched_at if catalog else None}


@router.get('/spec-versions')
def spec_versions(request: Request):
    store, _ = services(request)
    return version_options(store.version_catalog(cache_key(request.app.state.settings)))


@router.post('/spec-versions/refresh')
async def refresh_spec_versions(request: Request):
    store, workflow = services(request)
    settings = request.app.state.settings
    lock = request.app.state.version_refresh_lock
    if lock.locked():
        raise Conflict('版一覧を取得中です。完了後に画面を再読み込みしてください。')
    async with lock:
        try:
            paths = await workflow.kb.versioned_paths()
        except ServiceError as error:
            raise HTTPException(502, str(error)) from error
        catalog = VersionCatalog.from_paths(paths, settings)
        await finish_write(store.save_version_catalog, cache_key(settings), catalog)
    return version_options(catalog)


@router.get('/projects')
def projects(request: Request):
    store, _ = services(request)
    return [{'id': item.id, 'title': item.title, 'created_at': item.created_at, 'revision': item.revision,
             'status': item.runs[-1].status if item.runs else 'draft', 'is_owner': owned, 'is_public': public}
            for item, owned, public in store.visible_projects(browser_digest(request))]


def save_uploads(directory: Path, project: Project, originals: list[bytes]) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for attachment, data in zip(project.attachments, originals, strict=True):
            (directory / attachment.id).write_bytes(data)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise


async def read_project(request: Request) -> tuple[Project, list[bytes], str]:
    settings = request.app.state.settings
    async with request.form(max_files=settings.max_files, max_fields=3,
                            max_part_size=settings.max_input_chars * 4) as form:
        text = str(form.get('request', '')).strip()
        version = str(form.get('spec_version', ''))
        files = [value for _, value in form.multi_items() if isinstance(value, UploadFile)]
        if len(text) > settings.max_input_chars or len(files) > settings.max_files:
            raise HTTPException(413, '入力が上限を超えています。')
        attachments, originals = await read_attachments(files, settings)
    if not text and not attachments:
        raise ValueError('変更要求または添付資料を入力してください。')
    if len(text) + sum(len(item.text) for item in attachments) > settings.max_input_chars:
        raise HTTPException(413, '入力と添付の抽出文字数の合計が上限を超えています。')
    title = text.splitlines()[0][:80] if text else attachments[0].filename
    return Project(title=title, request=text, attachments=attachments), originals, version


async def read_attachments(files, settings):
    attachments, originals = [], []
    for file in files:
        data = await file.read(settings.max_file_bytes + 1)
        attachments.append(await asyncio.to_thread(extract, file.filename or 'unnamed', data, settings))
        originals.append(data)
    return attachments, originals


@router.post('/projects', status_code=201)
async def create_project(request: Request):
    store, _ = services(request)
    owner = browser_digest(request)
    project, originals, version = await read_project(request)
    if not version:
        raise ValueError('対象の仕様書バージョンを選択してください。')
    catalog = await asyncio.to_thread(store.version_catalog, cache_key(request.app.state.settings))
    if catalog is None:
        raise Conflict('版一覧を取得してから、対象の仕様書バージョンを選択してください。')
    project.spec_selection = catalog.select(version)
    directory = request.app.state.settings.data_dir / 'attachments' / project.id
    await asyncio.to_thread(save_uploads, directory, project, originals)
    try:
        await asyncio.to_thread(store.create, project, owner)
    except Exception:
        await asyncio.to_thread(shutil.rmtree, directory, True)
        raise
    return project_data(project, True, False)


@router.post('/extraction-previews', response_model=MaskPreview)
async def preview_new_extraction(request: Request):
    project, _, _ = await read_project(request)
    return await services(request)[1].ai.preview_extraction(project)


@router.post('/projects/{project_id}/extraction-previews', response_model=MaskPreview)
async def preview_saved_extraction(project_id: str, body: RunRequest, request: Request):
    store, workflow = services(request)
    await asyncio.to_thread(require_project_access, request, project_id, write=True)
    project = await asyncio.to_thread(store.get, project_id)
    editable(project)
    if project.revision != body.revision:
        raise Conflict('古い版です。案件を再読込みしてください。')
    return await workflow.ai.preview_extraction(project)


@router.get('/projects/{project_id}')
def project_detail(project_id: str, request: Request):
    access = require_project_access(request, project_id)
    return project_data(services(request)[0].get(project_id), *access)


@router.put('/projects/{project_id}/visibility')
def set_visibility(project_id: str, update: VisibilityUpdate, request: Request):
    require_project_access(request, project_id, write=True)
    services(request)[0].set_visibility(project_id, update.is_public)
    return {'is_public': update.is_public}


@router.delete('/projects/{project_id}', status_code=204)
def delete_project(project_id: str, request: Request):
    require_project_access(request, project_id, write=True)
    services(request)[0].delete(project_id)
    directory = request.app.state.settings.data_dir / 'attachments' / project_id
    shutil.rmtree(directory, ignore_errors=True)


@router.put('/projects/{project_id}/changes')
def save_changes(project_id: str, update: ChangeUpdate, request: Request):
    store, _ = services(request)
    access = require_project_access(request, project_id, write=True)
    project = store.update(project_id, lambda item: update_changes(item, update))
    return project_data(project, *access)


@router.post('/projects/{project_id}/changes/{change_id}/chat')
async def chat_about_requirement(project_id: str, change_id: str, body: RequirementChatRequest,
                                 request: Request) -> RequirementChatReply:
    store, workflow = services(request)
    await asyncio.to_thread(require_project_access, request, project_id, write=True)
    project = await asyncio.to_thread(store.get, project_id)
    check_chat_target(project, change_id, body)
    try:
        reply = await workflow.ai.chat_about_requirement(body)
    except ServiceError as error:
        raise HTTPException(502, str(error)) from error
    if reply.proposal:
        try:
            reply.proposal.validate_answers_for(body.draft)
        except ValueError as error:
            raise HTTPException(502, str(error)) from error
    check_chat_target(await asyncio.to_thread(store.get, project_id), change_id, body)
    return reply


def check_chat_target(project: Project, change_id: str, body: RequirementChatRequest) -> None:
    editable(project)
    if project.revision != body.revision:
        raise Conflict('古い版です。案件を再読込みしてください。')
    if body.draft.id != change_id:
        raise ValueError('要件 ID が一致しません。')
    if not any(change.id == change_id for change in project.changes):
        raise KeyError('要件が見つかりません。')


@router.post('/projects/{project_id}/extractions', status_code=202)
async def start_extraction(project_id: str, body: RunRequest, request: Request):
    await asyncio.to_thread(require_project_access, request, project_id, write=True)
    return await services(request)[1].start(project_id, 'extract', body.revision)


@router.post('/projects/{project_id}/runs', status_code=202)
async def start_generation(project_id: str, body: RunRequest, request: Request):
    await asyncio.to_thread(require_project_access, request, project_id, write=True)
    return await services(request)[1].start(project_id, 'generate', body.revision)


def accessible_run(run_id: str, request: Request, *, write: bool = False):
    browser_digest(request)
    project, run = services(request)[0].find_run(run_id)
    require_project_access(request, project.id, write=write)
    return project, run


@router.get('/runs/{run_id}')
def run_detail(run_id: str, request: Request):
    project, run = accessible_run(run_id, request)
    return {'project_id': project.id, 'run': run, 'stale': run.revision != project.revision}


@router.post('/runs/{run_id}/retry', status_code=202)
async def retry(run_id: str, request: Request):
    await asyncio.to_thread(accessible_run, run_id, request, write=True)
    return await services(request)[1].retry(run_id)


def find_proposal(store, project_id: str, proposal_id: str):
    project = store.get(project_id)
    for run in reversed(project.runs):
        for proposal in run.proposals.values():
            if proposal.id == proposal_id:
                return proposal
    raise KeyError('修正案が見つかりません。')


@router.get('/projects/{project_id}/proposals/{proposal_id}')
def proposal_detail(project_id: str, proposal_id: str, request: Request):
    require_project_access(request, project_id)
    return find_proposal(services(request)[0], project_id, proposal_id)


@router.get('/projects/{project_id}/proposals/{proposal_id}/download')
def download(project_id: str, proposal_id: str, request: Request, format: Literal['markdown', 'diff'] = 'markdown'):
    require_project_access(request, project_id)
    proposal = find_proposal(services(request)[0], project_id, proposal_id)
    content = proposal.modified if format == 'markdown' else proposal.diff
    extension = 'md' if format == 'markdown' else 'diff'
    return Response(content, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="proposal-{proposal.id}.{extension}"'})
