# 捕食者と被食者の群れ

[レポート課題](https://www.iba.t.u-tokyo.ac.jp/iba/AI/report.html)の第11問のためのシミュレータ。Couzinモデルで動く小魚（被食者）の群れを、複数の大魚（捕食者）が襲う。捕食者の戦略は、いまのところ「最も近い獲物を追う」だけである。

## 使い方

```powershell
uv run python -m src.viewer
```

| 指定 | 内容 |
|---|---|
| `--form torus` | 群れの形。`swarm`（集合）、`torus`（回転）、`parallel`（平行、既定） |
| `--seed 3` | 初期配置などの乱数を変える |
| `--set n_prey=200 flee_weight=0` | [設定](src/config.py) を上書きする |

最初の100秒は被食者だけで泳ぎ、群れを作る。`W` キーで捕食者の登場まで飛ばせる。被食者をクリックすると、反発、整列、誘引の領域と死角が見える。ほかの操作は画面の右下に表示する。

テストは次のコマンドで実行する。

```powershell
uv run python -m unittest
```

## 構成

| ファイル | 役割 |
|---|---|
| [src/config.py](src/config.py) | 設定と、群れの形ごとの値 |
| [src/sim.py](src/sim.py) | シミュレータ。描画は知らない |
| [src/viewer.py](src/viewer.py) | 描画と操作 |
| [docs/olson_ja.html](docs/olson_ja.html) | 文献 [3] と [4] の日本語解説 |

コードからは次のように使う。

```python
from src.config import FORMS, make_config
from src.sim import Simulation

sim = Simulation(make_config(**FORMS["torus"], n_prey=200), seed=0).run()
times = sim.catch_times()  # 捕食のあった時刻（秒）。times[0] が最初の捕食
polarization, rotation = sim.shape()  # 群れの向きのそろいと回転
```

## 規則

世界は正方形で、端は反対側につながる。全個体が一定の速さで泳ぎ、1ステップ（0.1秒）ごとに向きだけを変える。

**被食者**は、次の順に向きを決める [1]。

1. **反発:** 半径 `repulsion` 以内に仲間がいれば、離れる向きだけを考える。
2. **整列と誘引:** いなければ、整列領域の仲間の向きと、誘引領域の仲間がいる方向を足す。後ろの90度は死角になる。
3. **逃走:** 2 の向きを長さ1にそろえ、捕食者から離れる向きを `flee_weight` 倍して足す。反発しているときは逃げない [2]。
4. 向きに小さな揺らぎを加え、1秒に40度までの範囲で曲がる。

**捕食者**は、視野内で最も近い獲物に向かう。距離 `capture_radius` まで近づくと襲い、成否によらず `attack_interval` 秒は次を襲えない。捕食者どうしにも反発が働く。

### 設定の根拠

長さの単位は反発領域の半径で、およそ1体長にあたる [2]。

| 設定 | 値 | 根拠 |
|---|---|---|
| 被食者の数、速さ、旋回、視野角、揺らぎ | 100匹、3、40度/秒、270度、0.05 | [1] の図3の条件 |
| 捕食者の数 | 4匹 | [4] の共進化の実験（被食者100匹に4匹） |
| 捕食者の速さ | 3.75 | 被食者が20%遅い [5] |
| 捕食者の旋回 | 30度/秒 | 被食者の 6/8 倍 [3] |
| 捕食者の視野角 | 180度 | [3] |
| 捕食できる距離 | 1 | 獲物の反発領域に入ったら成功 [2] |
| 襲う間隔 | 1秒（10ステップ） | [3] |
| 混乱効果 | なし（既定） | `confusion=1` で、成功率が `1 / 獲物から 6 以内の匹数（獲物自身を含む）` になる [4] |
| 逃走の重み | 2 | 独自。これより強くしても、捕食の速さがほとんど変わらない |
| 捕食者に気づく距離 / 捕食者の視野 | 10 / 20 | 10 は独自。捕食者が2倍遠くまで見えるのは [3] |
| 世界の広さ、群れを作る時間 | 60、100秒 | 独自 |
| 群れの形ごとの領域の幅 | `FORMS` を参照 | 独自。[1] は3次元なので、2次元で同じ形になる値を探した |

1. Couzin et al. (2002) Collective Memory and Spatial Sorting in Animal Groups. *J. theor. Biol.* 218, 1–11.（[講義資料](https://www.iba.t.u-tokyo.ac.jp/iba/AI/Couzin23.pdf)）
2. Wood & Ackland (2007) [Evolving the selfish herd](https://pmc.ncbi.nlm.nih.gov/articles/PMC2169279/)
3. Olson et al. (2013) [Predator confusion is sufficient to evolve swarming behaviour](https://arxiv.org/abs/1209.3330)
4. Olson et al. (2016) [Evolution of swarming behavior is shaped by how predators attack](https://arxiv.org/abs/1310.6012)
5. Ivanov & Palamas (2022) [Collective Adaptation in Multi-Agent Systems](https://arxiv.org/abs/2209.06338)

### 小魚のパラメータ

| 変えたいもの | 設定 |
|---|---|
| 集団の数 | `n_prey` |
| 集団の密度 | `world`（世界全体の密度）、`repulsion`（群れの中の間隔） |
| 群れのパラメータ | `orientation`、`attraction`（領域の幅）、`prey_fov`、`noise`、`flee_weight` |

`n_prey` だけを変えると、世界全体の密度も変わる。密度をそろえるには `world` も変える。たとえば50匹なら `world=42.5` で既定と同じになる。

### 動作の確認

捕食者が最も近い獲物を追う場合の結果（32シードの平均）。

| 条件 | 群れの形 | 最初の捕食（秒） | 最初の30秒の捕食数（毎秒） |
|---|---|---|---|
| 既定 | 集合 | 4.5 | 0.86 |
| | 回転 | 5.1 | 0.77 |
| | 平行 | 5.5 | 0.70 |
| 逃走なし | 集合 | 4.3 | 1.15 |
| | 回転 | 4.8 | 1.06 |
| | 平行 | 4.9 | 1.00 |
| 混乱効果あり | 集合 | 9.4 | 0.13 |
| | 回転 | 11.3 | 0.13 |
| | 平行 | 14.8 | 0.10 |
