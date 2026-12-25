# Linux 向け Docker Compose

## 方針

- `test-sounding-board` の Azure CLI 認証ディレクトリをマウントする構成を参考にし、生成モデルと Microsoft-Decision-1 に Entra ID 認証を使う。
- 非公開の exmgai は `uv.lock` に従ってビルド時に取得し、GitHub トークンは BuildKit シークレットで渡す。
- 既存のアプリ設定と役割記述を読み取り専用でマウントし、SQLite と添付原本は名前付きボリュームに保存する。

## 結果

- [Compose 設定](../compose.yaml) と [Linux サーバーでの起動手順](../README.md#linux-サーバーで-docker-compose-を使う) を追加した。
- WSL 上の Docker でビルドと起動に成功した。UI とヘルス API、非 root ユーザーでの Azure CLI 実行、両 Entra ID クライアントの初期化、コンテナ再作成後の SQLite データ保持を確認した。
- 既存テスト194件が成功した。検証環境に Linux 版 Azure CLI のログイン済みキャッシュがないため、実トークンの取得と実モデルの呼び出しは未確認。

## 社内 LAN への直接公開

- 既定はループバックのまま。`AADD_BIND_HOST` に Docker ホストの社内 IPv4 を設定し、ブラウザーで使う IP または DNS 名を `allowed_hosts` に追加すると直接アクセスできる。
- WSL 上で非ループバック IPv4 への HTTP 接続、Compose の `healthy` 判定、許可していない `Host` の拒否を確認した。
