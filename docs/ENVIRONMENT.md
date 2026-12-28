# 実行環境の記録

調査日：2026-12-26（コマンドで実際に確認した値）

| 項目 | 内容 |
|---|---|
| OS | Windows 11 Pro 10.0.26300 |
| CPU | Intel Core i7-13620H（10コア / 16スレッド） |
| メモリ | 31.7 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（VRAM 8 GB、ドライバ 596.49）＋ Intel UHD Graphics |
| 空きディスク | C: 約535 GB |
| Python | 3.13.12（`AppData\Local\Programs\Python\Python313`） |
| Git | 2.55.0.windows.2 |
| GitHub CLI | インストール済み（2026-12-26時点で未ログイン） |
| WSL | 未インストール |
| ffmpeg | なし（動画はGIFで出力する） |
| スマートアプリコントロール | オフ（以前はオン。オンのときは torch の読み込みがブロックされていた） |

## Python パッケージ

プロジェクト専用の仮想環境 `.venv/` を使う（PC全体のPythonを汚さないため）。
入れるパッケージは `requirements.txt` に記録する。

調査時点でPC全体のPythonに入っていたもの：numpy 2.5.2、scipy 1.18.1、matplotlib 3.11.1、pillow 12.3.0。
taichi・torch は未インストールだった。

2026-12-27：`.venv` に taichi 1.7.4、numpy、scipy、matplotlib、pillow を導入（依頼者の承認済み）。torch は未承認・未導入。

2026-12-28：torch 2.14.1+cu126 を導入（依頼者の承認済み）。GPUで動作を確認。スマートアプリコントロールがオフなので読み込みはブロックされない。

注意：別のプログラム（Ollama）がGPUメモリを3.8〜5.7GB使っていることがある。学習は半精度計算（`amp`）で約2GBに収めている。

パッケージ配布元で確認した、Python 3.13 で入る版：
- taichi 1.7.4（PyPI）
- torch 2.14.1+cu126（PyTorch公式の配布元 https://download.pytorch.org/whl/cu126 ）
