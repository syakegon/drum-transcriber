# 使っているほかの人の成果物

[LICENSE](LICENSE)（MIT、Syakegon）は、このツールのために書いた部分の利用条件です。次のものには、それぞれの利用条件が適用されます。2026-12-29 に、固定している版の原文で確かめました。

| 名前 | 使い道 | 利用条件 | このリポジトリでの扱い |
| --- | --- | --- | --- |
| [SCNet](https://github.com/ZFTurbo/Music-Source-Separation-Training)（プログラム。Copyright (c) 2024 Roman Solovyev (ZFTurbo)） | ドラムの音の取り出し | MIT | `vendor/scnet/` に、変えずに同梱。文面は `vendor/scnet/LICENSE` |
| [SCNet XL IHF](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.15)（重み。ZFTurbo） | 同上 | MIT（[配布者の回答](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245#issuecomment-7675052794)） | 同梱しない。初回に配布元から取得 |
| [ADT_STR](https://github.com/pier-maker92/ADT_STR) v1.1.0（プログラム。Pierfrancesco Melucci ほか） | ドラムの採譜 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 同梱しない。初回に配布元から取得し、変えずに使う |
| [ADT_STR の重み](https://huggingface.co/Pierfrancesco/adt-str) | 同上 | 重みのページには記載がない。上のプログラムのページから案内されているので、同じ CC BY-SA 4.0 として扱っている | 同上 |
| [beat_this](https://github.com/CPJKU/beat_this)（プログラムと重み。Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria） | 拍と小節 | MIT | 同梱しない。初回に配布元から取得 |

- **学習に使われたデータ：** SCNet XL IHF は MUSDB18-HQ で学習しています。SCNet と beat_this の配布者は、学習データの権利が使い方に影響するかは、利用者が判断するよう書いています。どの重みも無保証です。
- **ADT_STR を直して配る場合：** CC BY-SA 4.0 の条件（作者の表示、変更の明示、同じ条件での公開）が適用されます。
- **Python の部品：** `uv` が各配布元から取得します（版は `uv.lock`）。MIT・BSD・Apache 2.0 などのほか、soxr は LGPL 2.1 以降、certifi と tqdm は MPL 2.0 を含みます。どれも同梱していません。NVIDIA の GPU を使う環境では、NVIDIA の部品も入り、その利用条件が適用されます。
- **ffmpeg：** 利用者が入れたものを、別のプログラムとして呼び出します。
