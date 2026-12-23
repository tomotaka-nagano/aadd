import hashlib
import json
import re

from pydantic import BaseModel, Field

from aadd.config import Settings
from aadd.models import SpecSelection, timestamp


UPK_MARKDOWN = r'^(?P<series>.*?)(?:^|/)(?i:upk)/(?P<version>[0-9]+(?:\.[0-9]+)+)/.+(?i:\.md)$'
VERSIONED_PATH = re.compile(UPK_MARKDOWN)


def version_key(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split('.')))


def cache_key(settings: Settings) -> str:
    identity = settings.model_dump(include={'kb_url', 'kb_headers', 'scope_paths', 'exclude_paths'})
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def matches_path(path: str, pattern: str) -> bool:
    return path.startswith(pattern) if pattern.endswith('/') else path == pattern


def in_scope(path: str, settings: Settings) -> bool:
    scopes, exclusions = settings.scope_paths, settings.exclude_paths
    return (not scopes or any(matches_path(path, scope) for scope in scopes)) and not any(
        matches_path(path, exclusion) for exclusion in exclusions)


class VersionedDocument(BaseModel):
    path: str
    series: str
    version: str


class VersionCatalog(BaseModel):
    fetched_at: str = Field(default_factory=timestamp)
    documents: list[VersionedDocument]

    @classmethod
    def from_paths(cls, paths: list[str], settings: Settings) -> 'VersionCatalog':
        documents = []
        for path in sorted(set(paths)):
            match = VERSIONED_PATH.fullmatch(path)
            if match and in_scope(path, settings):
                documents.append(VersionedDocument(path=path, **match.groupdict()))
        return cls(documents=documents)

    def versions(self) -> list[str]:
        return sorted({doc.version for doc in self.documents}, key=lambda item: (version_key(item), item), reverse=True)

    def select(self, version: str) -> SpecSelection:
        if version != 'latest' and version not in self.versions():
            raise ValueError('選択した仕様書バージョンが版一覧にありません。選び直してください。')
        limit = None if version == 'latest' else version_key(version)
        newest: dict[str, tuple[int, ...]] = {}
        for doc in self.documents:
            key = version_key(doc.version)
            if (limit is None or key <= limit) and key > newest.get(doc.series, ()):
                newest[doc.series] = key
        paths = [doc.path for doc in self.documents if version_key(doc.version) == newest.get(doc.series)]
        if not paths:
            raise ValueError('設定された検索範囲に対象となる版付き Markdown 仕様書がありません。')
        return SpecSelection(version=version, paths=paths)
