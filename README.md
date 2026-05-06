# Novel Chunker for RAG

長編小説テキストを、RAG投入向けに**意味境界を優先してチャンク分割**するPythonアプリです。  
GiNZA (`ja_ginza`) を使って文・固有表現を解析し、シーン分割とメタデータ生成を行います。

## 対応要件

- テキストファイルを読み込み
- シーン単位で分割（章見出し、区切り記号、場面転換キーワードを検出）
- シーン内を段落・文（意味境界）ベースで再分割
- チャンクサイズはデフォルト `300-800` トークン（調整可能）
- 前後 `20%` のオーバーラップ
- 各チャンクに以下メタデータを付与
  - 章番号（ファイル名ベース）
  - シーンID
  - 登場人物
  - 要約（約100トークン）
  - キーワード
- 保存ファイル名は `[元ファイル名] + [シーンID]` を先頭にした命名

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download ja_ginza
```

### GiNZA設定エラー (`compound_splitter -> split_mode`) の回避

環境によっては `ginza` 実行時に以下のエラーが出ることがあります。

- `Config error for 'compound_splitter'`
- `split_mode at root: None is not <class 'str'>`

その場合は、`ja_ginza` の設定ファイルで `compound_splitter` の `split_mode` を文字列で明示します。

```bash
python - <<'PY'
from pathlib import Path
import ja_ginza

cfg = Path(ja_ginza.__file__).parent / "ja_ginza-5.2.0" / "config.cfg"
text = cfg.read_text(encoding="utf-8")
text = text.replace(
    '[components.compound_splitter]\nfactory = "compound_splitter"\nsplit_mode = null',
    '[components.compound_splitter]\nfactory = "compound_splitter"\nsplit_mode = "C"',
)
cfg.write_text(text, encoding="utf-8")
print(f"patched: {cfg}")
PY
```

## 使い方

```bash
 python novel_chunker.py [input.txt] --output-dir ./chunks
```

### オプション

- `--min-tokens` (default: `300`)
- `--max-tokens` (default: `800`)
- `--target-tokens` (default: `550`)
- `--overlap-ratio` (default: `0.2`)

## 出力

`chunks/` 配下に1チャンク1ファイルのJSONを出力します。

出力ファイル例:

`chapter01_scene_001_scene_001_001.json`

JSONには本文とメタデータが含まれます。
