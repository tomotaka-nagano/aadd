from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock
from uuid import UUID

from fastapi.testclient import TestClient
import httpx
import pytest

from aadd.ai import AI, EXTRACT
from aadd.config import Settings
from aadd.external import ServiceError
from aadd.main import create_app
from aadd.models import Change, Extraction, MaskPreview, Project, ProposedClarificationAnswer
from aadd.models import RequirementChatReply, RequirementWording, Run
from aadd.redactor import Redactor
from test_workflow import FakeAI, FakeKB


def browser_app():
    directory = TemporaryDirectory(prefix='aadd-browser-')
    application = create_app(Settings(data_dir=Path(directory.name)), ai=BrowserAI(), kb=FakeKB())
    application.state.test_directory = directory
    return application


class BrowserAI(FakeAI):
    async def preview_extraction(self, project):
        data = {'target_roles': '装置の状態管理', 'request': project.request,
                'attachments': [item.model_dump() for item in project.attachments]}
        message = json.dumps(data, ensure_ascii=False).replace('秘密社', '[社1]')
        return MaskPreview(message=message, system_prompt=EXTRACT, response_schema=Extraction.model_json_schema())

    async def chat_about_requirement(self, body):
        if not body.history:
            return RequirementChatReply(reply='変更後の時間は何秒ですか？')
        answers = [ProposedClarificationAnswer(index=0, value=body.message)] if body.draft.questions else []
        return RequirementChatReply(reply='回答を変更後の仕様に反映できます。', proposal=RequirementWording(
            summary=body.draft.summary, before=body.draft.before, after=body.message, clarification_answers=answers))


@pytest.fixture
def client(tmp_path):
    application = create_app(Settings(data_dir=tmp_path, ai_config=tmp_path / 'missing.toml'), ai=FakeAI(), kb=FakeKB())
    with TestClient(application) as test_client:
        identify(test_client)
        yield test_client


def identify(client):
    response = client.post('/api/browser-id')
    assert response.status_code == 201
    identity = response.json()['id']
    assert UUID(identity).version == 4
    client.headers['X-AADD-Browser-ID'] = identity
    return identity


def seed_project(client, project):
    owner = sha256(UUID(client.headers['X-AADD-Browser-ID']).bytes).hexdigest()
    return client.app.state.store.create(project, owner)


def test_health_without_settings(client):
    assert client.get('/api/health').json() == {'status': 'ok', 'ai_configured': False}


def test_shutdown_closes_ai_even_when_lifespan_body_fails(tmp_path):
    ai = FakeAI()
    application = create_app(Settings(data_dir=tmp_path), ai=ai, kb=FakeKB())
    with pytest.raises(RuntimeError, match='application failed'):
        with TestClient(application):
            raise RuntimeError('application failed')
    assert ai.closed


def test_static_application(client):
    response = client.get('/')
    assert response.status_code == 200
    assert '変更要求' in response.text
    assert 'data-phase="changes"><span class="step-number">2</span>要件抽出</button>' in response.text
    assert '<h1 id="changes-heading">要件抽出</h1>' in response.text
    assert '<title>AI aided design environment.</title>' in response.text
    assert '<span>AI aided design environment.</span>' in response.text
    assert 'brand-caption' not in response.text
    assert client.get('/static/app.js').status_code == 200
    assert client.get('/static/style.css').status_code == 200


def test_create_edit_and_delete(client):
    assert client.post('/api/spec-versions/refresh').status_code == 200
    response = client.post('/api/projects', data={'request': '変更要求', 'spec_version': 'latest'},
                           files={'files': ('input.md', b'# spec')})
    assert response.status_code == 201
    project = response.json()
    assert project['attachments'][0]['text'] == '# spec'
    changes = {'revision': 0, 'changes': [{'id': 'change', 'summary': '変更', 'after': '新仕様'}]}
    updated = client.put(f'/api/projects/{project["id"]}/changes', json=changes)
    assert updated.json()['revision'] == 1
    assert client.put(f'/api/projects/{project["id"]}/changes', json=changes).status_code == 409
    assert client.get('/api/projects').json()[0]['id'] == project['id']
    assert client.delete(f'/api/projects/{project["id"]}').status_code == 204
    assert client.get(f'/api/projects/{project["id"]}').status_code == 404


def test_project_visibility_and_shared_permissions(client):
    other = TestClient(client.app)
    assert other.get('/api/projects').status_code == 401
    assert other.get('/api/projects', headers={'X-AADD-Browser-ID': 'bad'}).status_code == 401
    other_id = identify(other)
    owner_id = client.headers['X-AADD-Browser-ID']
    assert owner_id != other_id

    assert client.post('/api/spec-versions/refresh').status_code == 200
    created = client.post('/api/projects', data={'request': '非公開の変更', 'spec_version': 'latest'})
    assert created.status_code == 201
    project = created.json()
    url = f'/api/projects/{project["id"]}'
    assert project['is_owner'] and not project['is_public']
    assert other.get('/api/projects').json() == []
    assert other.get(url).status_code == 404
    assert other.put(url + '/visibility', json={'is_public': True}).status_code == 404

    assert client.put(url + '/visibility', json={'is_public': True}).json() == {'is_public': True}
    shared = other.get(url)
    assert shared.json()['request'] == '非公開の変更'
    assert not shared.json()['is_owner'] and shared.json()['is_public']
    assert 'owner_digest' not in shared.json() and owner_id not in shared.text
    assert client.get('/api/projects').json()[0]['is_owner']
    assert other.get('/api/projects').json()[0]['is_owner'] is False
    assert other.delete(url).status_code == 403
    assert other.put(url + '/visibility', json={'is_public': False}).status_code == 403
    assert other.put(url + '/changes', json={
        'revision': 0, 'changes': [{'summary': '編集', 'after': '変更'}]}).status_code == 403
    for endpoint in ('extraction-previews', 'extractions', 'runs'):
        assert other.post(f'{url}/{endpoint}', json={'revision': 0}).status_code == 403

    assert client.put(url + '/visibility', json={'is_public': False}).status_code == 200
    assert other.get('/api/projects').json() == []
    assert other.get(url).status_code == 404
    assert client.get(url).json()['revision'] == 0
    other.close()


@pytest.mark.parametrize('already_migrated', [False, True])
def test_legacy_project_is_shared_read_only(tmp_path, already_migrated):
    run = Run(kind='extract', revision=0)
    project = Project(title='既存案件', request='変更要求', runs=[run])
    with sqlite3.connect(tmp_path / 'aadd.sqlite3') as database:
        database.execute('CREATE TABLE projects (id TEXT PRIMARY KEY, body TEXT NOT NULL)')
        database.execute('INSERT INTO projects VALUES (?, ?)', (project.id, project.model_dump_json()))
        if already_migrated:
            database.execute('ALTER TABLE projects ADD COLUMN owner_digest TEXT')
            database.execute('ALTER TABLE projects ADD COLUMN is_public INTEGER NOT NULL DEFAULT 0')
    database.close()
    with TestClient(create_app(Settings(data_dir=tmp_path), ai=FakeAI(), kb=FakeKB())) as client:
        identify(client)
        url = f'/api/projects/{project.id}'
        item, = client.get('/api/projects').json()
        assert item['id'] == project.id and item['is_public'] and not item['is_owner']
        detail = client.get(url).json()
        assert detail['request'] == project.request and detail['is_public'] and not detail['is_owner']
        assert client.get(f'/api/runs/{run.id}').status_code == 200
        assert client.post(f'/api/runs/{run.id}/retry').status_code == 403
        assert client.put(url + '/visibility', json={'is_public': False}).status_code == 403
        assert client.delete(url).status_code == 403


def test_spec_versions_are_scanned_only_on_refresh_and_projects_keep_their_paths(tmp_path):
    settings = Settings(data_dir=tmp_path, scope_paths=['path/to/'], exclude_paths=['path/to/internal/'])
    kb = FakeKB()
    paths = [
        'path/to/specA/UPK/1.0000.001/specA_func1.md',
        'path/to/specA/upk/1.1201.001/specA_func1.md',
        'path/to/folder1/specB/upk/1.1201.001/specB_func1.md',
        'path/to/folder1/specB/upk/0.9246.002/specB_func1.md',
    ]
    kb.versioned_paths = AsyncMock(return_value=[*paths, 'outside/upk/9.0.0/a.md', 'path/to/internal/upk/8.0.0/a.md'])

    with TestClient(create_app(settings, ai=FakeAI(), kb=kb)) as client:
        identify(client)
        assert client.get('/api/spec-versions').json() == {'versions': [], 'fetched_at': None}
        assert client.post('/api/projects', data={'request': '変更', 'spec_version': 'latest'}).status_code == 409
        kb.versioned_paths.assert_not_awaited()
        response = client.post('/api/spec-versions/refresh')
        assert response.status_code == 200
        catalog = response.json()
        assert catalog['versions'] == ['1.1201.001', '1.0000.001', '0.9246.002']
        assert catalog['fetched_at']

    with TestClient(create_app(settings, ai=FakeAI(), kb=kb)) as client:
        identify(client)
        assert client.get('/api/spec-versions').json() == catalog
        assert client.post('/api/projects', data={'request': '変更'}).status_code == 422
        assert client.post('/api/projects', data={'request': '変更', 'spec_version': '9.0.0'}).status_code == 422
        saved = []
        for version, expected in [('latest', [1, 2]), ('1.0000.001', [0, 3]), ('0.9246.002', [3])]:
            response = client.post('/api/projects', data={'request': '変更', 'spec_version': version})
            assert response.status_code == 201
            project = response.json()
            assert project['spec_selection']['version'] == version
            assert set(project['spec_selection']['paths']) == {paths[i] for i in expected}
            saved.append(project)
        kb.versioned_paths.assert_awaited_once()
        kb.versioned_paths.side_effect = ServiceError('KB接続エラー')
        assert client.post('/api/spec-versions/refresh').status_code == 502
        assert client.get('/api/spec-versions').json() == catalog
        kb.versioned_paths.side_effect = None
        kb.versioned_paths.return_value = [*paths, 'path/to/specA/upk/2.0.0/specA_func1.md']
        assert client.post('/api/spec-versions/refresh').json()['versions'][0] == '2.0.0'
        project = saved[0]
        assert client.get(f'/api/projects/{project["id"]}').json()['spec_selection'] == project['spec_selection']

    other = settings.model_copy(update={'scope_paths': ['other/']})
    with TestClient(create_app(other, ai=FakeAI(), kb=kb)) as client:
        assert client.get('/api/spec-versions').json() == {'versions': [], 'fetched_at': None}
    assert kb.versioned_paths.await_count == 3


def test_invalid_input_and_origin(client):
    assert client.post('/api/projects').status_code == 422
    response = client.post('/api/projects', data={'request': '変更'}, headers={'Origin': 'http://attacker'})
    assert response.status_code == 403
    assert client.post('/api/projects', files={'files': ('old.doc', b'old')}).status_code == 422
    assert client.get('/api/projects', headers={'Host': 'attacker'}).status_code == 400


def test_busy_project_rejects_mutation(client):
    project = seed_project(client, Project(title='Test', request='変更', runs=[Run(kind='extract', revision=0)]))
    assert client.delete(f'/api/projects/{project.id}').status_code == 409
    response = client.post(f'/api/projects/{project.id}/runs', json={'revision': 0})
    assert response.status_code == 409


def test_run_completion_and_download(client, capsys):
    project = seed_project(client, Project(
        title='Test', request='変更', changes=[Change(summary='時間変更', after='2秒')]))
    response = client.post(f'/api/projects/{project.id}/runs', json={'revision': 0})
    assert response.status_code == 202
    run_id = response.json()['id']
    client.portal.call(wait_for_tasks, client.app.state.workflow)
    run = client.get(f'/api/runs/{run_id}').json()['run']
    assert run['status'] == 'completed'
    assert client.get(f'/api/runs/{run_id}').status_code == 200
    usage = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"event": "model_usage"' in line]
    assert len(usage) == 1 and usage[0]['run_id'] == run_id
    proposal = next(iter(run['proposals'].values()))
    url = f'/api/projects/{project.id}/proposals/{proposal["id"]}'
    assert client.get(url).json()['modified'] == '# 仕様\n2秒\n'
    assert client.get(url + '/download?format=diff').text == proposal['diff']
    assert client.get(url + '/download?format=bad').status_code == 422
    other = TestClient(client.app)
    identify(other)
    assert other.get(url).status_code == 404
    assert other.get(url + '/download').status_code == 404
    assert other.get(f'/api/runs/{run_id}').status_code == 404
    assert other.post(f'/api/runs/{run_id}/retry').status_code == 404
    visibility = f'/api/projects/{project.id}/visibility'
    assert client.put(visibility, json={'is_public': True}).status_code == 200
    assert other.get(f'/api/runs/{run_id}').status_code == 200
    assert other.post(f'/api/runs/{run_id}/retry').status_code == 403
    assert other.get(url).status_code == 200
    download = other.get(url + '/download?format=diff')
    assert download.text == proposal['diff']
    assert download.headers['content-disposition'] == f'attachment; filename="proposal-{proposal["id"]}.diff"'
    assert client.put(visibility, json={'is_public': False}).status_code == 200
    assert other.get(url + '/download?format=diff').status_code == 404
    other.close()


def test_requirement_chat_uses_draft_and_history_without_saving(client, monkeypatch):
    ai = client.app.state.workflow.ai
    reply = RequirementChatReply(reply='時間を変更できます。', proposal=RequirementWording(
        summary='時間変更', before='1秒', after='4秒'))
    chat = AsyncMock(return_value=reply)
    monkeypatch.setattr(ai, 'chat_about_requirement', chat, raising=False)
    saved = Change(id='timing', summary='時間変更', after='2秒')
    project = seed_project(client, Project(title='Test', request='変更', changes=[saved]))
    url = f'/api/projects/{project.id}/changes/timing/chat'
    body = {'revision': 0, 'draft': {**saved.model_dump(), 'before': '1秒'}, 'message': '4秒にしてください',
            'history': [{'message': '時間を変更したい', 'response': {'reply': '何秒ですか？'}}]}
    response = client.post(url, json=body)
    assert response.status_code == 200 and response.json() == reply.model_dump()
    request = chat.call_args.args[0]
    assert request.draft.before == '1秒' and request.history[0].response.reply == '何秒ですか？'
    assert client.app.state.store.get(project.id) == project
    assert client.post(url, json={**body, 'revision': 1}).status_code == 409
    assert client.post(url, json={**body, 'message': '  '}).status_code == 422
    assert client.post(url.replace('timing', 'missing'), json={
        **body, 'draft': {**body['draft'], 'id': 'missing'}}).status_code == 404
    assert chat.await_count == 1
    chat.side_effect = ServiceError('生成AIに接続できません。')
    assert client.post(url, json=body).status_code == 502


def test_chat_can_propose_answer_without_changing_wording(client, monkeypatch):
    ai = client.app.state.workflow.ai
    wording = {'summary': '時間変更', 'before': None, 'after': '4秒'}
    chat = AsyncMock(return_value=RequirementChatReply.model_validate({
        'reply': '回答を確認してください。',
        'proposal': {**wording, 'clarification_answers': [{'index': 0, 'value': '4秒'}]},
    }))
    monkeypatch.setattr(ai, 'chat_about_requirement', chat, raising=False)
    change = Change.model_validate({**wording, 'questions': [
        {'prompt': '何秒ですか？', 'reason': '時間を特定するため', 'blocking': True}]})
    project = seed_project(client, Project(title='Test', request='変更', changes=[change]))
    url = f'/api/projects/{project.id}/changes/{change.id}/chat'
    body = {'revision': 0, 'draft': change.model_dump(), 'message': '4秒'}
    response = client.post(url, json=body)
    assert response.status_code == 200
    assert response.json()['proposal']['clarification_answers'] == [{'index': 0, 'value': '4秒'}]
    assert client.app.state.store.get(project.id).changes[0].hold_reasons() == ['未回答：何秒ですか？']
    invalid_draft = {**body['draft'], 'questions': []}
    assert client.post(url, json={**body, 'draft': invalid_draft}).status_code == 502


def test_clarification_answers_persist_and_only_ready_requirements_generate(client):
    project = seed_project(client, Project(title='Test', request='異常通知と時間変更'))
    url = f'/api/projects/{project.id}'
    question = {'prompt': 'どの異常を通知しますか？', 'reason': '通知条件を決めるため',
                'options': ['電源異常'], 'blocking': True}
    held = {'id': 'notify', 'summary': '異常通知', 'after': '異常を通知する', 'questions': [question],
            'answers': {'0': {'kind': 'unknown', 'value': '確認先が不明'}}}
    ready = {'id': 'time', 'summary': '時間変更', 'after': '2秒',
             'questions': [{**question, 'blocking': False}]}
    assert client.put(url + '/changes', json={'revision': 0, 'changes': [held]}).status_code == 200
    assert client.post(url + '/runs', json={'revision': 1}).status_code == 422
    assert client.put(url + '/changes', json={'revision': 1, 'changes': [held, ready]}).status_code == 200
    saved = client.get(url).json()['changes'][0]
    assert saved['answers']['0'] == {'kind': 'unknown', 'value': '確認先が不明', 'confirmed': False}
    response = client.post(url + '/runs', json={'revision': 2})
    assert response.status_code == 202
    client.portal.call(wait_for_tasks, client.app.state.workflow)
    run = client.get(f'/api/runs/{response.json()["id"]}').json()['run']
    assert [change['id'] for change in run['changes']] == ['time']
    assert run['held_requirements'] == ['「異常通知」：分からない：どの異常を通知しますか？']
    assert client.app.state.workflow.ai.generated == [['time']]


@pytest.mark.parametrize(('answer', 'expected_status', 'details'), [
    ({'kind': 'option', 'value': '電源異常'}, 422, []),
    ({'kind': 'option', 'value': '電源異常', 'confirmed': True}, 202, ['対象は？ → 電源異常']),
    ({'kind': 'text', 'value': '温度異常', 'confirmed': True}, 202, ['対象は？ → 温度異常']),
    ({'kind': 'option', 'value': '候補にない値'}, None, []),
    ({'kind': 'unknown', 'confirmed': True}, None, []),
])
def test_clarification_confirmation_controls_generation(client, answer, expected_status, details):
    project = seed_project(client, Project(title='Test', request='異常通知'))
    url = f'/api/projects/{project.id}'
    change = {'summary': '異常通知', 'after': '異常を通知する',
              'questions': [{'prompt': '対象は？', 'reason': '通知条件', 'blocking': True, 'options': ['電源異常']}],
              'answers': {'0': answer}}
    saved = client.put(url + '/changes', json={'revision': 0, 'changes': [change]})
    if expected_status is None:
        assert saved.status_code == 422
        return
    assert saved.status_code == 200
    proposal_data = Change.model_validate(saved.json()['changes'][0]).proposal_data()
    assert proposal_data['confirmed_details'] == details
    assert 'answers' not in proposal_data and 'questions' not in proposal_data
    assert client.post(url + '/runs', json={'revision': 1}).status_code == expected_status
    client.portal.call(wait_for_tasks, client.app.state.workflow)


async def wait_for_tasks(engine):
    import asyncio
    await asyncio.gather(*list(engine.tasks))


def test_combined_input_limit(client):
    client.app.state.settings.max_input_chars = 5
    response = client.post('/api/projects', data={'request': 'ab'}, files={'files': ('a.txt', b'cdef')})
    assert response.status_code == 413


def test_streaming_request_limit(tmp_path):
    settings = Settings(data_dir=tmp_path, max_file_bytes=1, max_files=1, max_input_chars=1)
    with TestClient(create_app(settings)) as limited:
        identify(limited)
        response = limited.post('/api/projects', files={'files': ('a.txt', b'x' * (1024 * 1024 + 100))})
        assert response.status_code == 413


@pytest.fixture
def preview_client(client, tmp_path):
    roles = tmp_path / 'roles.md'
    roles.write_text('秘密社の装置状態管理', encoding='utf-8')
    settings = client.app.state.settings
    settings.target_roles_file = roles
    settings.retry_count = 0
    ai = AI(settings)
    ai.client = AsyncMock(side_effect=AssertionError('プレビューでモデルを呼んではいけない'))
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        assert request.url.path == '/mask'
        return httpx.Response(200, json={
            'masked_parts': [{'id': part['id'], 'masked_text': part['text'].replace('秘密社', '[社1]')}
                             for part in body['parts']],
            'mapping': [{'placeholder': '[社1]', 'canonical': '秘密社'}],
        })

    ai.redactor = Redactor(settings, httpx.MockTransport(handler))
    client.app.state.workflow.ai = ai
    return client, ai, requests


def test_preview_unsaved_request_and_attachment_without_persisting(preview_client):
    client, ai, requests = preview_client
    response = client.post('/api/extraction-previews', data={'request': '秘密社の仕様を変更'},
                           files={'files': ('秘密社.md', '秘密社の資料'.encode())})
    assert response.status_code == 200
    assert '秘密社' not in response.text
    assert 'mapping' not in response.json()
    data = json.loads(response.json()['message'])
    assert data['request'] == '[社1]の仕様を変更'
    assert data['target_roles'] == '[社1]の装置状態管理'
    assert data['attachments'][0]['filename'] == '[社1].md'
    assert data['attachments'][0]['text'] == '[社1]の資料'
    assert client.get('/api/projects').json() == []
    assert not (client.app.state.settings.data_dir / 'attachments').exists()
    assert [path for path, _ in requests] == ['/mask']
    ai.client.assert_not_awaited()


def test_preview_saved_project_leaves_changes_and_runs_untouched(preview_client):
    client, ai, _ = preview_client
    assert client.post('/api/spec-versions/refresh').status_code == 200
    project = client.post('/api/projects', data={'request': '秘密社の仕様を変更', 'spec_version': 'latest'}).json()
    before = client.get(f'/api/projects/{project["id"]}').json()
    response = client.post(f'/api/projects/{project["id"]}/extraction-previews', json={'revision': 0})
    assert response.status_code == 200
    assert json.loads(response.json()['message'])['request'] == '[社1]の仕様を変更'
    assert client.get(f'/api/projects/{project["id"]}').json() == before
    ai.client.assert_not_awaited()


def test_preview_rejects_invalid_input_limits_and_unsupported_attachments(preview_client):
    client, ai, requests = preview_client
    assert client.post('/api/extraction-previews').status_code == 422
    assert client.post('/api/extraction-previews', files={'files': ('old.doc', b'old')}).status_code == 422
    client.app.state.settings.max_input_chars = 5
    assert client.post('/api/extraction-previews', data={'request': 'abcdef'}).status_code == 413
    assert client.post('/api/extraction-previews', data={'request': 'ab'},
                       files={'files': ('a.txt', b'cdef')}).status_code == 413
    assert requests == []
    ai.client.assert_not_awaited()


def test_preview_saved_project_rejects_missing_busy_and_stale(preview_client):
    client, ai, requests = preview_client
    project = seed_project(client, Project(title='Test', request='変更', revision=1))
    url = f'/api/projects/{project.id}/extraction-previews'
    assert client.post(url, json={'revision': 0}).status_code == 409
    assert client.post('/api/projects/missing/extraction-previews', json={'revision': 0}).status_code == 404
    busy = seed_project(client, Project(title='Test', request='変更', runs=[Run(kind='extract', revision=0)]))
    assert client.post(f'/api/projects/{busy.id}/extraction-previews', json={'revision': 0}).status_code == 409
    assert requests == []
    ai.client.assert_not_awaited()


def test_preview_api_error_is_explicit_and_does_not_fall_back(preview_client):
    client, ai, _ = preview_client
    ai.redactor = Redactor(ai.settings, httpx.MockTransport(lambda request: httpx.Response(503)))
    response = client.post('/api/extraction-previews', data={'request': '秘密社の仕様を変更'})
    assert response.status_code == 422
    assert 'マスクAPI' in response.json()['detail']
    assert '秘密社' not in response.text
    assert client.get('/api/projects').json() == []
    ai.client.assert_not_awaited()
