"""
Type a video file name (or its number) and the whole pipeline runs automatically:
monitoring window -> result video / violation log / graphs -> summary -> results folder opens.

    python run_demo.py                       # choose from the list
    python run_demo.py site_workers_walking  # or give the name directly
"""
import json
import subprocess
import sys
from pathlib import Path

VIDEO_DIR = Path("source_files")
RESULTS = Path("results_monitor")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def list_videos():
    return sorted(p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXT)


def resolve(text, videos):
    text = text.strip().strip('"')
    if text.isdigit() and 1 <= int(text) <= len(videos):
        return videos[int(text) - 1]
    for cand in (Path(text), VIDEO_DIR / text):
        for p in (cand, cand.with_suffix(".mp4")):
            if p.is_file():
                return p
    return None


def pad(text, width):
    """Left-align text by screen width (Korean characters take two columns)."""
    w = sum(2 if ord(ch) > 0x1100 else 1 for ch in text)
    return text + " " * max(0, width - w)


def show_summary(video):
    path = RESULTS / f"summary_{video.stem}.json"
    if not path.exists():
        return
    s = json.load(open(path, encoding="utf-8"))
    b, i = s["baseline"], s["improved"]
    print("\n" + "=" * 56)
    print(f" 분석 완료: {video.name}  ({s['frames']}프레임, 작업자 {s['workers_tracked']}명 추적)")
    print("=" * 56)
    print(" " + pad("", 24) + pad("기존 방식", 12) + "개선 방식")
    for label, key in (("상태 깜빡임", "status_flips"), ("미착용 경고", "violation_alarms"),
                       ("0.5초 미만 순간 오탐", "short_alarms_under_0.5s")):
        print(" " + pad(label, 24) + pad(f"{b[key]:>5}", 12) + f"{i[key]:>5}")
    print(f" 위반 이벤트 기록: {s['violation_events']}건   |   처리 속도: {s['speed']['fps']} FPS")
    print(f" 결과 저장 위치: {RESULTS.resolve()}")
    print("=" * 56)


def main():
    if not VIDEO_DIR.is_dir():
        sys.exit("source_files 폴더가 없습니다. 프로젝트 폴더에서 실행하세요.")
    first = sys.argv[1] if len(sys.argv) > 1 else None
    while True:
        videos = list_videos()
        if first is None:
            print("\n[ 건설현장 안전모 착용 모니터링 ]  분석할 영상을 선택하세요")
            for n, v in enumerate(videos, 1):
                print(f"  {n}. {v.name}")
            first = input("\n파일 이름 또는 번호 입력 (종료: q) > ")
        if first.strip().lower() in ("q", "quit", "exit"):
            break
        video = resolve(first, videos)
        first = None
        if video is None:
            print("  해당 영상을 찾을 수 없습니다. 목록의 이름이나 번호를 입력하세요.")
            continue

        print(f"\n▶ {video.name} 분석을 시작합니다. (창에서 q, Esc 또는 X로 중지)")
        subprocess.run([sys.executable, "ppe_monitor.py", "--video", str(video), "--show"])
        show_summary(video)


if __name__ == "__main__":
    main()
