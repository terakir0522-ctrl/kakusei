"""引数なしで「学習 → 切替音の判定 → 画像の保存」を試せます。"""
import argparse
from pathlib import Path

from plot_audio import save_figure
from predict import CHUNK, LABELS, RATE, classify_audio, load_model, load_wav, write_predictions


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
DEMO = ROOT / "examples" / "demo_switch.wav"


def analyse(path, mode, demo=False):
    if path.suffix.lower() != ".wav":
        raise ValueError("WAVファイルを指定してください。AudacityのプロジェクトはWAVに書き出せます。")
    audio = load_wav(path)
    if len(audio) == 0:
        raise ValueError("音声サンプルがありません。")
    if mode == "plot":
        image = OUTPUT / f"{path.stem}_spectrogram.png"
        save_figure(image, audio)
    else:
        model_path = OUTPUT / "model.npz"
        if not model_path.is_file():
            raise ValueError("先に引数なしで main.py を実行し、学習してください。")
        rows = classify_audio(audio, load_model(model_path))
        csv_path = OUTPUT / f"{path.stem}_prediction.csv"
        write_predictions(csv_path, rows)
        # 同梱の切替音は、作成時に2～6秒にだけエンジン音を加えた。
        truth = [int(2 <= start / RATE < 6) for start, _, _ in rows] if demo else None
        image = OUTPUT / f"{path.stem}_prediction.png"
        save_figure(image, audio, rows, truth)
        for number, name in enumerate(LABELS):
            print(f"{name}　{sum(label == number for _, label, _ in rows)} 区間")
        print(f"0.5秒ごとの判定　{csv_path}")
        if len(audio) % CHUNK:
            print(f"末尾の {len(audio) % CHUNK / RATE:.3f} 秒は画像に表示し、判定からは省きました。")
    print(f"スペクトログラム　{image}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode")
    for name, help_text in [("predict", "学習したモデルでWAVを判定し、画像とCSVを保存"),
                            ("plot", "WAVのスペクトログラム画像を保存")]:
        sub = actions.add_parser(name, help=help_text)
        sub.add_argument("wav", type=Path, help="対象のWAVファイル")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    try:
        if args.mode is None:
            from train import run
            report = run(OUTPUT)
            print(f"別に生成した合成テスト音での区間正解率　{report['synthetic_test_accuracy']:.1%}")
            analyse(DEMO, "predict", demo=True)
        else:
            analyse(args.wav, args.mode)
    except (OSError, ValueError, EOFError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
