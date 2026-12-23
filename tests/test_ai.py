import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from exmgai import AsyncClient
from exmgai.decision import DecisionResponse
import httpx
import pytest
from typesafe_sdk import Noul, NoulAnswer

from aadd.ai import AI, DocumentMasks, PLAN_EXTRACT, document_masks, necessity, parse_response, tokenizer
from aadd.config import Settings, load_settings
from aadd.document_edits import NumberedSpecification, apply_edits, line_offsets
from aadd.external import ServiceError
from aadd.models import Attachment, Change, Extraction, ExtractionPlan, Project, Snapshot
from aadd.models import DocumentEdit, GeneratedEdits, SpecificationSearch
from aadd.models import RequirementChatRequest
from aadd.redactor import MaskResult, Redactor
from aadd.usage import RunUsage, run_usage
from test_redactor import read_markdown_upload


def read_redactor_request(request):
    if not request.headers['Content-Type'].startswith('multipart/form-data'):
        return json.loads(request.content)
    manifest, file = read_markdown_upload(request)
    return {**manifest, 'upload': file, 'upload_name': manifest['parts'][0]['file']['filename'],
            'parts': [{'id': '0', 'text': file.decode('utf-8')}]}


def proposal_edit(old, new, start=1, end=None):
    return {'start_line': start, 'end_line': start if end is None else end, 'old_text': old, 'new_text': new}


def unnumber(text):
    return ''.join(line.split(' | ', 1)[1] for line in text.splitlines(keepends=True))


@pytest.fixture(autouse=True)
def redaction_api(monkeypatch):
    requests = []

    def handler(request):
        body = read_redactor_request(request)
        requests.append((request.url.path, body))
        if request.url.path == '/mask':
            return httpx.Response(200, json={
                'masked_parts': [{'id': part['id'], 'masked_text': part['text']} for part in body['parts']],
                'mapping': [],
            })
        return httpx.Response(200, json={'restored_text': body['text']})

    monkeypatch.setattr('aadd.ai.Redactor', lambda settings: Redactor(settings, httpx.MockTransport(handler)))
    return requests


@pytest.fixture
def role_settings(tmp_path):
    roles = tmp_path / 'target_roles.md'
    roles.write_text('**装置状態管理**\n\n- 起動・停止・待機の状態遷移を管理します。\n', encoding='utf-8')
    return Settings(target_roles_file=roles)


def test_real_sdk_noul_contract():
    question = Noul(instructions='修正が必要ですか？')
    assert question.model_dump()['type'] == 'noul'
    response = DecisionResponse(model='microsoft-decision-1', usage={'input_tokens': 100},
                                answers={'needs_modification': NoulAnswer(noul=0.93)})
    assert necessity(response).score == 0.93
    assert necessity(response).model == 'microsoft-decision-1'


@pytest.mark.parametrize('score', [-0.1, 1.1, float('nan')])
def test_invalid_probability(score):
    with pytest.raises(ValueError):
        necessity(SimpleNamespace(answers={'needs_modification': NoulAnswer(noul=score)}, model='decision'))


def test_missing_answer():
    with pytest.raises(ValueError):
        necessity(SimpleNamespace(answers={}, model='decision'))


def test_structured_content_contract():
    result = parse_response(SimpleNamespace(content={'changes': [{'summary': '変更', 'after': '新仕様'}]}), Extraction)
    assert result.changes[0].before is None


async def test_missing_config_is_actionable(tmp_path, role_settings):
    ai = AI(role_settings.model_copy(update={'ai_config': tmp_path / 'missing.toml'}))
    with pytest.raises(ServiceError, match='AI設定がありません'):
        await ai.extract(Project(title='Test', request='変更'))


async def test_assessment_uses_sdk_question_and_probability(monkeypatch):
    response = DecisionResponse(model='microsoft-decision-1', usage={},
                                answers={'needs_modification': NoulAnswer(noul=0.91)})
    method = AsyncMock(return_value=response)
    client = SimpleNamespace(context_window=128000, decision=SimpleNamespace(system_one=method))
    ai = AI(Settings())
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text='# 仕様', sha256='hash')
    assert (await ai.assess(Change(summary='変更'), document)).score == 0.91
    assert isinstance(method.call_args.args[1]['needs_modification'], Noul)
    method.assert_awaited_once()


async def test_assessment_uses_context_window_from_env_toml(tmp_path, monkeypatch):
    config = tmp_path / 'env.toml'
    config.write_text(
        '[auth]\ntype = "api_key"\n'
        '[[models]]\nname = "custom-decision"\nprovider = "foundry"\n'
        'endpoint = "https://example.test"\ndeployment = "decision"\n'
        'api_key = "test-key"\ncontext_window = 64000\n',
        encoding='utf-8',
    )
    ai = AI(Settings(ai_config=config, decision_model='custom-decision', retry_count=0))
    response = DecisionResponse(model='decision', usage={},
                                answers={'needs_modification': NoulAnswer(noul=0.7)})
    method = AsyncMock(return_value=response)
    text = '# 前半\n' + ' x' * 18000 + '\n# 後半\n' + ' y' * 18000
    document = Snapshot(document_id='a', file_path='a.md', text=text, sha256='hash')
    try:
        client = await ai.client('custom-decision')
        monkeypatch.setattr(client.decision, 'system_one', method)
        await ai.assess(Change(summary='変更'), document)
    finally:
        await ai.close()
    method.assert_awaited_once()
    state, questions = method.call_args.args
    assert json.loads(state)['specification'] == text
    assert 32000 < len(tokenizer().encode(state + questions['needs_modification'].instructions)) <= 64000 - 2048


async def test_assessment_splits_only_oversized_sections_and_uses_max(monkeypatch):
    ai = AI(Settings())
    secret = '秘密社'
    requests = use_sensitive_redactor(ai, secret)
    parts = [
        '# 短い章\n## 分割しない\n' + ' x' * 16000 + '\n',
        '# 長い章\n~~~md\n# コード内\n~~~\n' + ' y' * 7000 + '\n',
        '## 前半\n' + ' z' * 16000 + f'\n{secret}\n',
        '## 後半\n' + ' w' * 10000,
    ]
    responses = [DecisionResponse(model=f'decision-{i}', usage={'input_tokens': 100},
                                  answers={'needs_modification': NoulAnswer(noul=score)})
                 for i, score in enumerate([0.3, 0.8, 0.9, 0.2])]
    method = AsyncMock(side_effect=responses)
    client = SimpleNamespace(context_window=32000, decision=SimpleNamespace(system_one=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text=''.join(parts), sha256='hash')
    usage = RunUsage()
    token = run_usage.set(usage)
    try:
        result = await ai.assess(Change(summary=secret), document)
    finally:
        run_usage.reset(token)
    assert (result.score, result.model) == (0.9, 'decision-2')
    assert usage.decision.calls == 4
    payloads = []
    for call in method.await_args_list:
        state, questions = call.args
        question = questions['needs_modification'].instructions
        assert len(tokenizer().encode(state + question)) <= 32000 - 2048
        assert secret not in state
        payloads.append(json.loads(state))
    assert [p['specification'] for p in payloads] == [part.replace(secret, '[社1]') for part in parts]
    assert all(p['change']['summary'] == '[社1]' for p in payloads)
    assert [path for path, _ in requests] == ['/mask', '/mask']


async def test_assessment_splits_overlong_line_without_losing_text(monkeypatch):
    ai = AI(Settings(max_input_tokens=200))
    response = DecisionResponse(model='decision', usage={},
                                answers={'needs_modification': NoulAnswer(noul=0.7)})
    method = AsyncMock(return_value=response)
    client = SimpleNamespace(context_window=32000, decision=SimpleNamespace(system_one=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text='"\\日本語' * 200, sha256='hash')
    await ai.assess(Change(summary='変更'), document)
    parts = []
    for call in method.await_args_list:
        state, questions = call.args
        assert len(tokenizer().encode(state + questions['needs_modification'].instructions)) <= 200
        parts.append(json.loads(state)['specification'])
    assert len(parts) > 1
    assert ''.join(parts) == document.text


async def test_assessment_rejects_change_that_alone_exceeds_budget(monkeypatch):
    ai = AI(Settings(max_input_tokens=200))
    method = AsyncMock()
    client = SimpleNamespace(context_window=32000, decision=SimpleNamespace(system_one=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text='短い仕様書', sha256='hash')
    with pytest.raises(ServiceError, match='トークン上限'):
        await ai.assess(Change(summary=' x' * 300), document)
    method.assert_not_awaited()


async def test_structured_invalid_response_is_retried(monkeypatch, role_settings):
    responses = [SimpleNamespace(content={'changes': [{'summary': ''}]}),
                 SimpleNamespace(content={'changes': [{'summary': '変更'}]})]
    method = AsyncMock(side_effect=responses)
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    ai = AI(role_settings)
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    result = await ai.extract(Project(title='Test', request='変更'))
    assert len(result.changes) == 1
    assert method.await_count == 2


async def test_token_budget_stops_without_truncating():
    ai = AI(Settings(max_input_tokens=1))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000)
    with pytest.raises(ServiceError, match='トークン上限'):
        await ai.budget('長い入力文です。' * 100, client)


async def test_close_releases_all_clients_only_once():
    ai = AI(Settings())
    generation, decision = AsyncMock(spec=AsyncClient), AsyncMock(spec=AsyncClient)
    ai.clients.update(generation=generation, decision=decision)
    await ai.close()
    await ai.close()
    generation.close.assert_awaited_once()
    decision.close.assert_awaited_once()
    assert not ai.clients


async def test_close_attempts_all_clients_and_surfaces_failures():
    ai = AI(Settings())
    generation, decision = AsyncMock(spec=AsyncClient), AsyncMock(spec=AsyncClient)
    failure = RuntimeError('SDK close failed')
    generation.close.side_effect = failure
    ai.clients.update(generation=generation, decision=decision)
    with pytest.raises(ExceptionGroup, match='AIクライアントの終了処理') as caught:
        await ai.close()
    assert caught.value.exceptions == (failure,)
    generation.close.assert_awaited_once()
    decision.close.assert_awaited_once()


async def test_extract_includes_roles_as_separate_scope(monkeypatch, role_settings):
    response = SimpleNamespace(content={'changes': [{'summary': '停止処理を変更'}]})
    method = AsyncMock(return_value=response)
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    ai = AI(role_settings)
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    project = Project(title='Test', request='停止処理を変更',
                      attachments=[Attachment(filename='request.md', text='詳細の変更要求')])
    await ai.extract(project)
    data = json.loads(method.call_args.args[0])
    assert data['target_roles'] == role_settings.target_roles_file.read_text(encoding='utf-8').strip()
    assert data['request'] == project.request
    assert data['attachments'][0]['text'] == '詳細の変更要求'
    prompt = method.call_args.kwargs['system_prompt']
    assert prompt == PLAN_EXTRACT
    assert '独立して確認できる要件ごとに1項目' in prompt
    assert '範囲外の変更は含めない' in PLAN_EXTRACT
    assert '役割記述は変更要求ではありません' in PLAN_EXTRACT


@pytest.mark.parametrize('content', [None, '', ' \n\t ', b'\xff\xfe'])
async def test_invalid_roles_stop_before_ai_call(tmp_path, monkeypatch, content):
    path = tmp_path / 'target_roles.md'
    if isinstance(content, str):
        path.write_text(content, encoding='utf-8')
    elif content is not None:
        path.write_bytes(content)
    ai = AI(Settings(target_roles_file=path))
    structured = AsyncMock()
    monkeypatch.setattr(ai, 'structured', structured)
    with pytest.raises(ServiceError, match='役割記述'):
        await ai.extract(Project(title='Test', request='変更'))
    structured.assert_not_awaited()


async def test_roles_character_limit(role_settings, monkeypatch):
    role_settings.max_input_chars = 1
    ai = AI(role_settings)
    method = AsyncMock()
    monkeypatch.setattr(ai, 'structured', method)
    with pytest.raises(ServiceError, match='役割記述が文字数上限'):
        await ai.extract(Project(title='Test', request='変更'))
    method.assert_not_awaited()


def test_role_path_is_relative_to_config(tmp_path, monkeypatch):
    config = tmp_path / 'config.toml'
    config.write_text('target_roles_file = "roles/target.md"\n', encoding='utf-8')
    monkeypatch.setenv('AADD_CONFIG', str(config))
    assert load_settings().target_roles_file == tmp_path / 'roles' / 'target.md'


async def test_no_in_scope_changes_returns_empty_without_retry(monkeypatch, role_settings):
    method = AsyncMock(return_value=SimpleNamespace(content={'changes': []}))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    ai = AI(role_settings)
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    result = await ai.extract(Project(title='Test', request='他のユニット内部の変更'))
    assert result.changes == []
    assert 'changesを空配列' in method.call_args.kwargs['system_prompt']
    method.assert_awaited_once()


def use_sensitive_redactor(ai, secret, *, fail_at=None):
    requests = []
    mapping = [{'placeholder': '[社1]', 'canonical': secret, 'category': '社名', 'surfaces': [secret],
                'confidence': 'certain', 'decided_by': 'dictionary', 'occurrences': []}]

    def handler(request):
        body = read_redactor_request(request)
        requests.append((request.url.path, body))
        if request.url.path == fail_at:
            return httpx.Response(503, json={'detail': secret})
        if request.url.path == '/mask':
            return httpx.Response(200, json={
                'masked_parts': [{'id': part['id'], 'masked_text': part['text'].replace(secret, '[社1]')}
                                 for part in body['parts']], 'mapping': mapping,
            })
        assert body['mapping'] == mapping
        return httpx.Response(200, json={'restored_text': body['text'].replace('[社1]', secret)})

    ai.redactor = Redactor(ai.settings, httpx.MockTransport(handler))
    return requests


@pytest.mark.parametrize('as_json', [False, True])
async def test_extract_masks_all_inputs_and_restores_json_values(monkeypatch, role_settings, as_json):
    secret = '秘密"社\\開発\n部'
    role_settings.target_roles_file.write_text(secret, encoding='utf-8')
    ai = AI(role_settings)
    requests = use_sensitive_redactor(ai, secret)
    content = {'changes': [{'summary': '[社1]を変更', 'before': None, 'after': '[社1]',
                            'sources': ['[社1].md'], 'unknowns': ['[社1]を確認'],
                            'questions': [{'prompt': '[社1]ですか？', 'reason': '通知先の確認', 'blocking': True,
                                           'options': ['[社1]', '別の通知先']}]}]}
    method = AsyncMock(return_value=SimpleNamespace(content=json.dumps(content) if as_json else content))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    project = Project(title='Test', request=secret, attachments=[Attachment(filename=secret + '.md', text=secret)])
    result = await ai.extract(project)
    data = json.loads(method.call_args.args[0])
    assert data['target_roles'] == data['request'] == data['attachments'][0]['text'] == '[社1]'
    assert data['attachments'][0]['filename'] == '[社1].md'
    assert secret not in str(method.call_args)
    assert result.changes[0].summary == secret + 'を変更'
    assert result.changes[0].after == secret
    assert result.changes[0].before is None
    assert result.changes[0].sources == [secret + '.md']
    assert result.changes[0].unknowns == [secret + 'を確認']
    assert result.changes[0].questions[0].prompt == secret + 'ですか？'
    assert result.changes[0].questions[0].options == [secret, '別の通知先']
    assert requests[0][0] == '/mask'
    assert all(path == '/unmask' for path, _ in requests[1:])


async def test_requirement_chat_masks_messages_and_restores_proposal(monkeypatch):
    secret = '秘密社'
    ai = AI(Settings())
    use_sensitive_redactor(ai, secret)
    method = AsyncMock(return_value=SimpleNamespace(content={
        'reply': '[社1]に通知します。', 'proposal': {'summary': '通知', 'before': None, 'after': '[社1]に通知する'}}))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    body = RequirementChatRequest(revision=0, draft=Change(summary='通知', after=secret), message=secret,
                                  history=[{'message': secret, 'response': {'reply': secret}}])
    reply = await ai.chat_about_requirement(body)
    sent = json.loads(method.call_args.args[0])
    assert sent['message'] == sent['draft']['after'] == '[社1]'
    assert sent['history'][0]['message'] == sent['history'][0]['response']['reply'] == '[社1]'
    assert reply.reply == '秘密社に通知します。' and reply.proposal.after == '秘密社に通知する'


async def test_generate_masks_specification_and_restores_full_markdown(monkeypatch):
    secret = '秘密社'
    ai = AI(Settings())
    requests = use_sensitive_redactor(ai, secret)
    change = Change(id='c1', summary=secret + 'を変更', before=secret, after=secret + 'の新仕様')
    method = AsyncMock(return_value=SimpleNamespace(content={
        'edits': [proposal_edit('[社1]', '# [社1]\n\n新仕様')],
        'summary': '[社1]の変更', 'change_ids': ['c1'],
    }))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='仕様/停止制御.v2.xlsx', text=secret, sha256='hash')
    result = await ai.generate([change], document)
    data = json.loads(method.call_args.args[0])
    assert data['specification'] == '1 | [社1]'
    assert data['changes'][0]['before'] == '[社1]'
    assert secret not in str(method.call_args)
    assert result.modified == '# 秘密社\n\n新仕様'
    assert result.summary == '秘密社の変更'
    assert result.change_ids == ['c1']
    document_input = [body for path, body in requests if path == '/mask'][1]
    assert document_input['upload_name'] == '停止制御.v2.md'
    assert document_input['upload'] == secret.encode('utf-8')


@pytest.mark.parametrize('padding', ['', ' 状態' * 1800 + '\r\n'])
async def test_generation_changes_only_the_specified_occurrence(monkeypatch, padding):
    ai = AI(Settings(max_input_tokens=1100, retry_count=0))
    line = '停止時間は1秒。'
    original = f'# 通常停止\r\n{line}\r\n{padding}# 異常停止\r\n{line}\r\n'
    target = 5 if padding else 4

    async def complete(message, **kwargs):
        specification = json.loads(message)['specification']
        if f'{target} | {line}' in specification:
            return SimpleNamespace(content={'edits': [proposal_edit(line, '停止時間は2秒。', target)],
                                            'summary': '異常停止を変更', 'change_ids': ['c']})
        return SimpleNamespace(content={'edits': [], 'summary': '', 'change_ids': []})

    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=complete))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='d', file_path='a.md', text=original, sha256='hash')
    result = await ai.generate([Change(id='c', summary='異常停止を変更')], document)
    assert result.modified == f'# 通常停止\r\n{line}\r\n{padding}# 異常停止\r\n停止時間は2秒。\r\n'


async def test_generation_recovers_original_line_positions_when_file_mask_reformats_markdown(monkeypatch):
    ai = AI(Settings())
    secret = '秘密\r\n部署'
    original = f'# 仕様\r\n{secret}\r\n停止時間は1秒。\r\n備考: なし\r\n'
    calls = []

    def handler(request):
        body = read_redactor_request(request)
        if request.url.path == '/unmask':
            return httpx.Response(200, json={'restored_text': body['text'].replace('[社1]', secret)})
        texts = [part['text'] for part in body['parts']]
        calls.append(texts)
        if body.get('upload_name'):
            texts = ['# 仕様\n\n停止時間は1秒。\n']
        mapping = []
        if secret in texts[0]:
            start = texts[0].index(secret)
            mapping = [{'placeholder': '[社1]', 'canonical': secret,
                        'occurrences': [{'part': '0', 'span': [start, start + len(secret)]}]}]
        return httpx.Response(200, json={'masked_parts': [
            {'id': str(index), 'masked_text': text.replace(secret, '[社1]')} for index, text in enumerate(texts)
        ], 'mapping': mapping})

    async def complete(message, **kwargs):
        assert json.loads(message)['specification'] == '1 | # 仕様\r\n2 | [社1]\r\n4 | 停止時間は1秒。\r\n5 | 備考: なし\r\n'
        edit = proposal_edit('停止時間は1秒。\r\n備考: なし', '停止時間は2秒。\r\n備考: 確認済み', 4, 5)
        return SimpleNamespace(content={'edits': [edit],
                                        'summary': '仕様変更', 'change_ids': ['c']})

    ai.redactor = Redactor(ai.settings, httpx.MockTransport(handler))
    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=complete))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='d', file_path='a.md', text=original, sha256='hash')
    result = await ai.generate([Change(id='c', summary='停止変更')], document)
    assert calls[-2:] == [[original], [original]]
    assert result.modified == original.replace('1秒', '2秒').replace('なし', '確認済み')


async def test_large_document_generation_outputs_only_edits_and_preserves_untouched_text(monkeypatch):
    ai = AI(Settings())
    original = '# 仕様\r\n' + ' x' * 30000 + '\r\n停止時間は1秒。\r\n末尾\r\n'
    content = {'edits': [proposal_edit('停止時間は1秒。', '停止時間は2秒。', 3)],
               'summary': '停止時間変更', 'change_ids': ['c']}
    method = AsyncMock(return_value=SimpleNamespace(content=content))
    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text=original, sha256='hash')
    result = await ai.generate([Change(id='c', summary='停止時間を2秒に変更')], document)
    assert len(tokenizer().encode(original)) >= 30000
    assert len(tokenizer().encode(json.dumps(content, ensure_ascii=False))) < client.max_output_tokens
    assert method.call_args.kwargs['response_format'] is GeneratedEdits
    assert unnumber(json.loads(method.call_args.args[0])['specification']) == original
    assert result.modified == original.replace('停止時間は1秒。', '停止時間は2秒。')
    assert result.change_ids == ['c']


@pytest.mark.parametrize('limited_by', ['setting', 'context'])
async def test_generation_splits_oversized_input_and_combines_edits(monkeypatch, limited_by):
    limit = 1100
    ai = AI(Settings(max_input_tokens=limit if limited_by == 'setting' else 50000))
    sections = ['# はじめに\r\n変更なし。\r\n', '## 停止\r\n停止時間は1秒。\r\n' + ' 状態' * 1800 + '\r\n',
                '## 再開\r\n再開時間は3秒。\r\n']
    original = ''.join(sections)
    chunks = []

    async def complete(message, *, system_prompt, response_format):
        size = len(tokenizer().encode(
            message + system_prompt + json.dumps(response_format.model_json_schema(), ensure_ascii=False)))
        assert size <= limit
        data = json.loads(message)
        assert data['partial'] is True
        assert [change['id'] for change in data['changes']] == ['a', 'b']
        text = unnumber(data['specification'])
        chunks.append(text)
        for key, row, old, new in [('a', 4, '停止時間は1秒。', '停止時間は2秒。'),
                                   ('b', 7, '再開時間は3秒。', '再開時間は4秒。')]:
            if old in text:
                return SimpleNamespace(content={'edits': [proposal_edit(old, new, row)],
                                                'summary': f'{key}の変更', 'change_ids': [key]})
        return SimpleNamespace(content={'edits': [], 'summary': '', 'change_ids': []})

    context = limit + 1024 + 1024 if limited_by == 'context' else 128000
    client = SimpleNamespace(context_window=context, max_output_tokens=1024, chat=SimpleNamespace(create=complete))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='d', file_path='a.md', text=original, sha256='hash')
    result = await ai.generate([Change(id='a', summary='停止変更'), Change(id='b', summary='再開変更')], document)
    assert len(chunks) > len(sections)
    assert chunks[0] == sections[0] and chunks[-1] == sections[-1]
    assert ''.join(chunks) == original
    assert result.modified == original.replace('1秒', '2秒').replace('3秒', '4秒')
    assert result.summary == 'aの変更\nbの変更'
    assert result.change_ids == ['a', 'b']


async def test_generation_keeps_mask_placeholder_intact_at_split(monkeypatch):
    ai = AI(Settings(max_input_tokens=1100))
    secret = '秘密社'
    requests = use_sensitive_redactor(ai, secret)
    original = ' 状態' * 1000 + secret + ' 状態' * 1000
    parts = []

    async def complete(message, **kwargs):
        assert secret not in message
        part = unnumber(json.loads(message)['specification'])
        parts.append(part)
        if '[社1]' in part:
            return SimpleNamespace(content={'edits': [proposal_edit('[社1]', '[社1]の新仕様')],
                                            'summary': '[社1]の変更', 'change_ids': ['c']})
        return SimpleNamespace(content={'edits': [], 'summary': '', 'change_ids': []})

    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=complete))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='d', file_path='a.md', text=original, sha256='hash')
    result = await ai.generate([Change(id='c', summary='仕様変更')], document)
    assert len(parts) > 1 and sum('[社1]' in part for part in parts) == 1
    assert ''.join(parts) == original.replace(secret, '[社1]')
    assert result.modified == original.replace(secret, secret + 'の新仕様')
    assert [path for path, _ in requests].count('/mask') == 2


@pytest.mark.parametrize(('anchor', 'row', 'error'), [('alpha', 1, '反映できなかった'), ('beta', 3, '範囲外')])
async def test_generation_rejects_incomplete_or_out_of_part_edits(monkeypatch, anchor, row, error):
    ai = AI(Settings(max_input_tokens=1100, retry_count=0))
    original = '# alpha\n' + ' 状態' * 1200 + '\n# beta\n'

    async def complete(message, **kwargs):
        if '# alpha' in json.loads(message)['specification']:
            return SimpleNamespace(content={'edits': [proposal_edit(anchor, 'new', row)],
                                            'summary': '変更', 'change_ids': ['a']})
        return SimpleNamespace(content={'edits': [], 'summary': '', 'change_ids': []})

    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=complete))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='d', file_path='a.md', text=original, sha256='hash')
    with pytest.raises(ServiceError, match=error):
        await ai.generate([Change(id='a', summary='変更A'), Change(id='b', summary='変更B')], document)


def test_edits_use_original_ranges_and_support_insertion_deletion_and_adjacent_edits():
    original = '# Keep\r\nalpha beta gamma\r\n[link](target)\r\n'
    edits = [
        DocumentEdit(**proposal_edit('gamma', '', 2)),
        DocumentEdit(**proposal_edit('beta ', 'gamma ', 2)),
        DocumentEdit(**proposal_edit('alpha ', 'alpha added ', 2)),
    ]
    spec = NumberedSpecification(original, list(range(len(original) + 1)), line_offsets(original))
    ranges = spec.locate(original, 0, edits, edits)
    assert apply_edits(original, ranges) == '# Keep\r\nalpha added gamma \r\n[link](target)\r\n'


@pytest.mark.parametrize(('text', 'edits', 'reason'), [
    ('abc', [proposal_edit('missing', 'new')], '一致しません'),
    ('abc\nother', [proposal_edit('abc', 'new', 2)], '一致しません'),
    ('abc\nother', [proposal_edit('abc', 'new', 2, 1)], '範囲外'),
    ('abc abc', [proposal_edit('abc', 'new')], '一意ではありません'),
    ('aaa', [proposal_edit('aa', 'new')], '一意ではありません'),
    ('abcdef', [proposal_edit('abc', 'new'), proposal_edit('bcde', 'other')], '重複'),
    ('abc', [proposal_edit('abc', 'new'), proposal_edit('abc', 'other')], '重複'),
    ('abc', [proposal_edit('abc', 'abc')], '変更のない'),
])
async def test_generation_rejects_invalid_edits_without_changing_original(monkeypatch, text, edits, reason):
    ai = AI(Settings(retry_count=0))
    content = {'edits': edits,
               'summary': '変更', 'change_ids': ['c']}
    method = AsyncMock(return_value=SimpleNamespace(content=content))
    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text=text, sha256='hash')
    with pytest.raises(ServiceError, match=reason):
        await ai.generate([Change(id='c', summary='変更')], document)
    assert document.text == text


@pytest.mark.parametrize('edits', [[], [proposal_edit('', '追加')]])
async def test_generation_rejects_empty_edits_or_empty_anchor(monkeypatch, edits):
    ai = AI(Settings(retry_count=0))
    content = {'edits': edits, 'summary': '変更', 'change_ids': ['c']}
    method = AsyncMock(return_value=SimpleNamespace(content=content))
    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text='仕様', sha256='hash')
    with pytest.raises(ServiceError, match='生成AIの処理'):
        await ai.generate([Change(id='c', summary='変更')], document)


@pytest.mark.parametrize('retry', [False, True])
async def test_generation_reports_actual_stages_including_lock_wait_and_retry(monkeypatch, retry):
    ai = AI(Settings(retry_count=int(retry)))
    stages, requests = [], []
    waiting = asyncio.Event()

    async def progress(message):
        stages.append(int(message[0]))
        if stages == [1]:
            waiting.set()

    def handler(request):
        assert stages[-1] == (3 if request.url.path == '/mask' else 6)
        requests.append(request.url.path)
        body = read_redactor_request(request)
        if request.url.path == '/mask':
            return httpx.Response(200, json={
                'masked_parts': [{'id': part['id'], 'masked_text': part['text']} for part in body['parts']],
                'mapping': [],
            })
        return httpx.Response(200, json={'restored_text': body['text']})

    async def complete(*args, **kwargs):
        assert stages[-1] == 4
        if retry and stages.count(4) == 1:
            raise ConnectionError('temporary failure')
        return SimpleNamespace(content={'edits': [proposal_edit('# 旧仕様', '# 新仕様')],
                                        'summary': '変更', 'change_ids': ['c']})

    def parse(response, schema):
        assert stages[-1] == 5
        return parse_response(response, schema)

    original_fits = ai.fits

    async def fits(*args):
        assert stages[-1] == 3
        return await original_fits(*args)

    ai.redactor = Redactor(ai.settings, httpx.MockTransport(handler))
    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=complete))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    monkeypatch.setattr(ai, 'fits', fits)
    monkeypatch.setattr('aadd.ai.parse_response', parse)
    document = Snapshot(document_id='a', file_path='a.md', text='# 旧仕様', sha256='hash')
    await ai.chat_lock.acquire()
    task = asyncio.create_task(ai.generate([Change(id='c', summary='変更')], document, progress=progress))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=5)
        assert stages == [1] and not requests and not task.done()
    finally:
        ai.chat_lock.release()
        result = await asyncio.wait_for(task, timeout=5)
    assert result.modified == '# 新仕様'
    assert stages == [1, 2, 3, *([4] if retry else []), 4, 5, 6, 6]
    assert requests[:2] == ['/mask', '/mask']
    assert all(path == '/unmask' for path in requests[2:])


async def test_decision_masks_inputs_without_unmasking(monkeypatch):
    ai = AI(Settings())
    requests = use_sensitive_redactor(ai, '秘密社')
    response = DecisionResponse(model='microsoft-decision-1', usage={},
                                answers={'needs_modification': NoulAnswer(noul=0.91)})
    method = AsyncMock(return_value=response)
    client = SimpleNamespace(context_window=128000, decision=SimpleNamespace(system_one=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path=r'仕様\起動制御.XLSX', text='秘密社', sha256='hash')
    result = await ai.assess(Change(summary='秘密社'), document)
    data = json.loads(method.call_args.args[0])
    assert data['change']['summary'] == data['specification'] == '[社1]'
    assert '秘密社' not in str(method.call_args)
    assert result.score == 0.91
    assert [path for path, _ in requests] == ['/mask', '/mask']
    assert requests[1][1]['upload_name'] == '起動制御.md'
    assert requests[1][1]['upload'] == '秘密社'.encode('utf-8')


async def test_server_converted_document_is_masked_by_reference_and_reused():
    ai = AI(Settings(retry_count=0))
    content_hash = 'b' * 64
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body['parts'])
        return httpx.Response(200, json={
            'masked_parts': [{'id': '0', 'masked_text': '| [社1] |'}], 'mapping': [],
        })

    ai.redactor = Redactor(ai.settings, httpx.MockTransport(handler))
    doc = Snapshot(document_id='d', file_path='仕様/制御.xlsx', text='| 秘密社 |', sha256='hash',
                   redactor_content_hash=content_hash)
    token = document_masks.set(DocumentMasks())
    try:
        first = await ai.mask_document(doc)
        second = await ai.mask_document(doc)
    finally:
        document_masks.reset(token)
    assert first == second
    assert first.masked_parts[0].masked_text == '| [社1] |'
    assert calls == [[{'id': '0', 'content_hash': content_hash}]]


@pytest.mark.parametrize('operation', ['assess', 'generate'])
async def test_failed_markdown_upload_prevents_model_call(monkeypatch, operation):
    ai = AI(Settings(retry_count=0))
    calls = []

    def handler(request):
        body = read_redactor_request(request)
        calls.append(body)
        if 'upload' in body:
            return httpx.Response(503)
        return httpx.Response(200, json={
            'masked_parts': [{'id': part['id'], 'masked_text': part['text']} for part in body['parts']],
            'mapping': [],
        })

    ai.redactor = Redactor(ai.settings, httpx.MockTransport(handler))
    method = AsyncMock()
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000,
                             chat=SimpleNamespace(create=method), decision=SimpleNamespace(system_one=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text='# 仕様', sha256='hash')
    with pytest.raises(ServiceError, match='マスクAPI'):
        change = Change(summary='変更')
        if operation == 'generate':
            await ai.generate([change], document)
        else:
            await ai.assess(change, document)
    assert len(calls) == 2 and calls[1]['upload'] == document.text.encode('utf-8')
    method.assert_not_awaited()


async def test_standalone_document_mask_is_reused_and_conflicting_labels_restore(monkeypatch):
    ai = AI(Settings())
    batches = []

    def handler(request):
        body = read_redactor_request(request)
        if request.url.path == '/mask':
            batches.append((body['parts'], body.get('upload_name')))
            text = '文書の社名' if body['parts'] == [{'id': '0', 'text': '文書の社名'}] else '要求の社名'
            return httpx.Response(200, json={
                'masked_parts': [{'id': p['id'], 'masked_text': p['text'].replace(text, '[社1]')}
                                 for p in body['parts']],
                'mapping': [{'placeholder': '[社1]', 'canonical': text}],
            })
        text = body['text']
        for item in body['mapping']:
            text = text.replace(item['placeholder'], item['canonical'])
        return httpx.Response(200, json={'restored_text': text})

    async def generate(message, **kwargs):
        data = json.loads(message)
        source = unnumber(data['specification'])
        assert source != data['changes'][0]['summary']
        assert '文書の社名' not in message and '要求の社名' not in message
        return SimpleNamespace(content={'edits': [proposal_edit(source, source + 'の新仕様')],
                                        'summary': data['changes'][0]['summary'],
                                        'change_ids': ['c']})

    ai.redactor = Redactor(ai.settings, httpx.MockTransport(handler))
    response = DecisionResponse(model='decision', usage={'input_tokens': 100},
                                answers={'needs_modification': NoulAnswer(noul=0.9)})
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=generate),
                             decision=SimpleNamespace(system_one=AsyncMock(return_value=response)))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    doc = Snapshot(document_id='d', file_path='d.md', sha256='hash', text='文書の社名')
    change = Change(id='c', summary='要求の社名')
    token = document_masks.set(DocumentMasks())
    try:
        await ai.assess(change, doc)
        await ai.assess(change, doc)
        result = await ai.generate([change], doc)
        await ai.assess(change, doc.model_copy(update={'file_path': '仕様/別仕様.xlsx'}))
    finally:
        document_masks.reset(token)
    assert [(batch, name) for batch, name in batches if name is not None] == [
        ([{'id': '0', 'text': '文書の社名'}], 'd.md'),
        ([{'id': '0', 'text': '文書の社名'}], '別仕様.md'),
    ]
    assert all(not any(part['text'] == '文書の社名' for part in batch)
               for batch, _ in batches if len(batch) > 1)
    assert (result.modified, result.summary) == ('文書の社名の新仕様', '要求の社名')


async def test_usage_counts_model_response_before_failed_validation(monkeypatch, role_settings):
    role_settings.retry_count = 0
    ai = AI(role_settings)
    ai.rates[role_settings.generation_model] = (2.0, 4.0)
    method = AsyncMock(return_value=SimpleNamespace(content={'changes': [{'summary': ''}]},
                                                    input_tokens=100, output_tokens=50))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    usage = RunUsage()
    token = run_usage.set(usage)
    try:
        with pytest.raises(ServiceError):
            await ai.extract(Project(title='Test', request='変更'))
    finally:
        run_usage.reset(token)
    assert usage.generation.calls == 1
    assert usage.generation.estimated_usd == pytest.approx(0.0004)
    assert usage.generation.unpriced_calls == 0


async def test_refine_sends_masked_excerpt_and_resolves_valid_evidence(monkeypatch, role_settings):
    ai = AI(role_settings)
    requests = use_sensitive_redactor(ai, '秘密社')
    document = Snapshot(document_id='d', file_path='秘密社.md', sha256='hash',
                        text='# 仕様\n\n' + ('無関係な行\n' * 50) + '停止時間は秘密社構成で1秒')
    draft = ExtractionPlan(changes=[Change(summary='時間変更', after='2秒')],
                           searches=[SpecificationSearch(query='停止時間', question='現状は何秒か')])

    async def reply(message, **kwargs):
        data = json.loads(message)
        assert '秘密社' not in message and '秘密社.md' not in message
        assert len(data['evidence']) == 1
        assert len(data['evidence'][0]['excerpt'].splitlines()) < 10
        assert '停止時間は[社1]構成で1秒' in data['evidence'][0]['excerpt']
        return SimpleNamespace(content={'changes': [{
            'summary': '時間変更', 'before': '1秒', 'after': '2秒', 'sources': ['変更要求'],
            'evidence_ids': ['kb_1'],
        }]})

    method = AsyncMock(side_effect=reply)
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    result = await ai.refine({'request': '停止時間を2秒に変更'}, draft, [('kb_1', document, '停止時間')])
    assert result.changes[0].before == '1秒' and result.changes[0].after == '2秒'
    assert result.changes[0].sources[0] == '変更要求'
    assert result.changes[0].sources[1] == '秘密社.md（現行仕様）'
    document_input = [body for path, body in requests if path == '/mask'][1]
    assert document_input['upload_name'] == '秘密社.md'
    assert document_input['upload'] == document.text.encode('utf-8')


async def test_refine_rejects_unsent_document_reference(monkeypatch, role_settings):
    role_settings.retry_count = 0
    ai = AI(role_settings)
    response = SimpleNamespace(content={'changes': [{'summary': '時間変更', 'evidence_ids': ['not_sent']}]})
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000,
                             chat=SimpleNamespace(create=AsyncMock(return_value=response)))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='d', file_path='d.md', sha256='hash', text='停止時間は1秒')
    with pytest.raises(ServiceError, match='生成AIの処理'):
        await ai.refine({'request': '時間変更'}, ExtractionPlan(changes=[]), [('kb_1', document, '停止時間')])


@pytest.mark.parametrize('operation', ['extract', 'generate', 'assess'])
async def test_mask_failure_prevents_model_call(monkeypatch, role_settings, operation):
    role_settings.retry_count = 0
    ai = AI(role_settings)
    use_sensitive_redactor(ai, '秘密社', fail_at='/mask')
    method = AsyncMock()
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000,
                             chat=SimpleNamespace(create=method), decision=SimpleNamespace(system_one=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text='秘密社', sha256='hash')
    with pytest.raises(ServiceError, match='マスクAPI') as error:
        if operation == 'extract':
            await ai.extract(Project(title='Test', request='秘密社'))
        elif operation == 'generate':
            await ai.generate([Change(summary='秘密社')], document)
        else:
            await ai.assess(Change(summary='秘密社'), document)
    assert '秘密社' not in str(error.value)
    method.assert_not_awaited()


async def test_unmask_failure_does_not_return_masked_result(monkeypatch, role_settings):
    role_settings.retry_count = 0
    ai = AI(role_settings)
    use_sensitive_redactor(ai, '秘密社', fail_at='/unmask')
    method = AsyncMock(return_value=SimpleNamespace(content={'changes': [{'summary': '[社1]'}]}))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    with pytest.raises(ServiceError, match='マスクAPI'):
        await ai.extract(Project(title='Test', request='秘密社'))
    method.assert_awaited_once()


async def test_unmask_failure_prevents_applying_document_edits(monkeypatch):
    ai = AI(Settings(retry_count=0))
    use_sensitive_redactor(ai, '秘密社', fail_at='/unmask')
    content = {'edits': [proposal_edit('[社1]', '[社1]の新仕様')],
               'summary': '変更', 'change_ids': ['c']}
    method = AsyncMock(return_value=SimpleNamespace(content=content))
    client = SimpleNamespace(context_window=128000, max_output_tokens=1024, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    document = Snapshot(document_id='a', file_path='a.md', text='秘密社', sha256='hash')
    with pytest.raises(ServiceError, match='マスクAPI'):
        await ai.generate([Change(id='c', summary='変更')], document)
    assert document.text == '秘密社'
    method.assert_awaited_once()


@pytest.mark.parametrize('operation', ['generate', 'assess'])
async def test_masked_input_budget_is_checked_before_model_call(monkeypatch, operation):
    ai = AI(Settings(max_input_tokens=2000))
    method = AsyncMock()
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000,
                             chat=SimpleNamespace(create=method), decision=SimpleNamespace(system_one=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))

    def mask(texts):
        parts = [{'id': str(index), 'masked_text': '機密' * 10000} for index in range(len(texts))]
        return MaskResult(masked_parts=parts, mapping=[])

    monkeypatch.setattr(ai.redactor, 'mask', AsyncMock(side_effect=mask))
    unchanged = MaskResult(masked_parts=[{'id': '0', 'masked_text': '仕様'}], mapping=[])
    monkeypatch.setattr(ai.redactor, 'mask_markdown', AsyncMock(return_value=unchanged))
    document = Snapshot(document_id='a', file_path='a.md', text='仕様', sha256='hash')
    with pytest.raises(ServiceError, match='トークン上限'):
        if operation == 'generate':
            await ai.generate([Change(summary='変更')], document)
        else:
            await ai.assess(Change(summary='変更'), document)
    ai.redactor.mask.assert_awaited_once()
    ai.redactor.mask_markdown.assert_awaited_once_with(document.text, filename='a.md')
    method.assert_not_awaited()


async def test_preview_uses_extraction_input_without_ai_config_or_model_call(monkeypatch, role_settings, tmp_path):
    role_settings.ai_config = tmp_path / 'missing.toml'
    ai = AI(role_settings)
    requests = use_sensitive_redactor(ai, '秘密社')
    build = AsyncMock(side_effect=AssertionError('プレビューではモデルを生成しない'))
    monkeypatch.setattr(ai, 'client', build)
    project = Project(title='Test', request='秘密社の変更',
                      attachments=[Attachment(filename='秘密社.md', text='秘密社の仕様')])
    preview = await ai.preview_extraction(project)
    build.assert_not_awaited()
    assert [path for path, _ in requests] == ['/mask']
    assert '秘密社' not in preview.model_dump_json()
    assert 'mapping' not in preview.model_dump()
    assert json.loads(preview.message)['attachments'][0]['text'] == '[社1]の仕様'
    assert preview.response_schema == ExtractionPlan.model_json_schema()
    method = AsyncMock(return_value=SimpleNamespace(content={'changes': []}))
    client = SimpleNamespace(context_window=128000, max_output_tokens=16000, chat=SimpleNamespace(create=method))
    monkeypatch.setattr(ai, 'client', AsyncMock(return_value=client))
    await ai.extract(project)
    assert method.call_args.args[0] == preview.message
    assert method.call_args.kwargs['system_prompt'] == preview.system_prompt


async def test_preview_rejects_missing_roles_before_masking(monkeypatch, tmp_path, redaction_api):
    ai = AI(Settings(target_roles_file=tmp_path / 'missing.md'))
    build = AsyncMock()
    monkeypatch.setattr(ai, 'client', build)
    with pytest.raises(ServiceError, match='役割記述'):
        await ai.preview_extraction(Project(title='Test', request='変更'))
    build.assert_not_awaited()
    assert redaction_api == []
