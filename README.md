# 攪拌混合プロセスの粒子ベース世界モデル

世界モデル講義2026 最終課題（自作テーマ）。

攪拌槽で粘い流体を混ぜる様子を粒子法シミュレータ（2D MLS-MPM）で作り、それを学習した世界モデル（グラフネットワーク型の学習シミュレータ）について次の2点を調べる。

1. **汎化**：未学習の羽根形状や粘度に、長期予測がどこまで通用するか。
2. **設計探索の信頼性**：世界モデルが選んだ「効率のよい混ぜ方」は、シミュレータ上でも本当に良いか。

実機との一致は主張せず、シミュレータを正解とした範囲で検証する。

## 文書

- [docs/HANDOVER.md](docs/HANDOVER.md)：テーマ検討の結論と方針
- [docs/PLAN.md](docs/PLAN.md)：開発計画
- [docs/PROGRESS.md](docs/PROGRESS.md)：進捗の記録
- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)：実行環境

## フォルダ構成

```
sim/           シミュレータ
model/         世界モデル
experiments/   実験の設定と実行スクリプト
eval/          評価指標と分析
reports/       図表と考察
data/ checkpoints/ outputs/   生成物（Git管理外）
```

## 環境の作り方

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## シミュレータの実行

```powershell
.venv\Scripts\python -m experiments.run_sim experiments/configs/stage1_base.json
```

結果は `outputs/stage1_base/` に保存される（軌道 `trajectory.npz`、動画 `stir.gif`、時系列グラフ `log.png`、要約 `summary.json`）。
条件を変えるときは `--set mu0=0.1 omega=6 --name 別名` のように指定する。

基準条件の結果：

![基準条件の攪拌の様子](reports/stage1/stage1_base_strip.png)
