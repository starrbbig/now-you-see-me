"""촬영 시작 도우미. 저장소 맨 위의 촬영시작.bat을 더블클릭하면 이것이 돈다.

순서: 최신 코드·설정 받기(git pull) -> 조건 번호 고르기 -> 걷는 사람 입력 -> 카메라 점검(ready)
      -> 녹화기 -> 녹화 검사(check_pilot) -> 메모 파일·데이터 폴더 열기 -> 바뀐 영역·설정 올리기(git push)
장소 이름, 저장 위치, 파일럿 여부는 번호에 따라 정해져 있어서 노트북이 바뀌어도 같다.

시험용: python shoot.py --source 동영상.avi --data-root D:\시험   (카메라 점검을 건너뛰고 동영상으로 녹화기를 돈다)
"""
import argparse
import datetime
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LAST_WALKERS = HERE / ".last_walkers.txt"
DATA_ROOT = r"C:\shadow_data"

# 번호 -> (설명, 조건 코드, 장소, 파일럿)
# 바닥: B·S1·S2·S3 = 지금 타일(어두운 바닥), BL·S1L·S2L·S3L = 밝은 판을 깐 바닥 (2026-10-28 결정)
# 밝은 바닥은 노출을 -7로 고정한다. 판이 타일보다 약 4배 밝아 -6이면 스탠드를 켤 여유가 없다(2026-10-29 결정)
BRIGHT = {"BL", "S1L", "S2L", "S3L", "EL"}
BRIGHT_EXPOSURE = -7
MENU = [
    ("파일럿 - 메인 모퉁이 (연습, 따로 저장)", "B", "hallA", True),
    ("B    어두운 바닥(지금 타일), 형광등만 (24회)", "B", "hallA", False),
    ("S1   어두운 바닥, 형광등 + 약한 스탠드 (12회)", "S1", "hallA", False),
    ("S2   어두운 바닥, 형광등 + 강한 스탠드 (12회)", "S2", "hallA", False),
    ("S3   어두운 바닥, 스탠드 더 강하게 (S2도 거의 다 잡힐 때만, 12회)", "S3", "hallA", False),
    ("BL   밝은 바닥(판, 노출 -7), 형광등만 (24회)", "BL", "hallA", False),
    ("S1L  밝은 바닥, 형광등 + 약한 스탠드 (12회)", "S1L", "hallA", False),
    ("S2L  밝은 바닥, 형광등 + 강한 스탠드 (12회)", "S2L", "hallA", False),
    ("S3L  밝은 바닥, 스탠드 더 강하게 (S3을 찍었을 때만, 12회)", "S3L", "hallA", False),
    ("빈 장면 - 어두운 바닥 (사람 없이 45분)", "E", "hallA", False),
    ("빈 장면 - 밝은 바닥 (사람 없이 45분)", "EL", "hallA", False),
    ("파일럿 - 두 번째 모퉁이 (연습, 따로 저장)", "P2", "hallB", True),
    ("P2   두 번째 모퉁이, 형광등만 (12회, 최종발표 전)", "P2", "hallB", False),
    ("파일럿 - 밝은 바닥(판, 노출 -7): 판·스탠드 확인 (따로 저장)", "BL", "hallA", True),
]

NOTES = """촬영 메모 ({session})
노트북: {computer}   조건: {condition}   장소: {location}   걷는 사람: {walkers}
시작: {start}

[걷는 사람 키와 옷 색]
{walker_lines}
[카메라·삼각대를 건드렸나] 아니오 / 예(언제, 정지 스윕 다시 했나):

[행인·문 열림·조명 변화 등 (대략 시각과 함께)]


[스탠드 위치·전구 (스탠드 조건만)]


[그 밖에]

"""


def say(text=""):
    print(text, flush=True)


def ask(prompt, default=""):
    try:
        value = input(prompt).strip().lstrip("﻿")  # 입력을 파일로 넘길 때 붙는 BOM
    except EOFError:  # 입력 창이 닫힘: 같은 질문을 끝없이 반복하지 않고 멈춘다
        raise SystemExit("\n입력이 끝나서 멈춥니다.")
    return value or default


def yes(prompt, default=True):
    mark = "[Y/n]" if default else "[y/N]"
    value = ask(f"{prompt} {mark} ").lower()
    return default if not value else value.startswith("y")


def git(*args, check=False):
    # stdin을 막아 둔다. 안 그러면 git이 이 창의 키보드 입력을 가져갈 수 있다
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          encoding="utf-8", errors="replace", check=check)


def pull():
    if shutil.which("git") is None:
        say("[주의] git이 없어 최신 코드를 받지 못했습니다. GitHub Desktop에서 Pull 한 뒤 다시 시작하세요.")
        return
    r = git("pull", "--ff-only")
    if r.returncode == 0:
        say("최신 코드·설정 받음: " + (r.stdout.strip().splitlines() or ["완료"])[-1])
    else:
        say("[주의] 최신 코드를 받지 못했습니다(인터넷 또는 이 노트북에서 고친 파일 때문). 지금 있는 그대로 진행합니다.")
        say("       " + (r.stderr.strip().splitlines() or [""])[-1])


def choose():
    say("\n어떤 촬영인가요?")
    for i, (label, *_rest) in enumerate(MENU, 1):
        say(f"  {i}  {label}")
    while True:
        v = ask("번호를 누르고 Enter: ")
        if v.isdigit() and 1 <= int(v) <= len(MENU):
            return MENU[int(v) - 1]
        say("  1~%d 중에서 고르세요." % len(MENU))


def walkers():
    last = LAST_WALKERS.read_text(encoding="utf-8").strip() if LAST_WALKERS.exists() else ""
    say("\n걷는 사람 이름을 띄어 써서 입력하세요(예: 규호 우주 영재). 매번 달라도 됩니다.")
    while True:
        v = ask(f"걷는 사람{' (Enter = 지난번: ' + last + ')' if last else ''}: ", last)
        names = v.split()
        if names:
            break
        say("  한 명 이상 입력하세요.")
    if len(names) != 3:
        say(f"  [참고] 계획은 3명입니다. {len(names)}명이면 같은 사람이 더 여러 번 걸어서 시행 수(B·BL 24회, 나머지 12회)를 채웁니다.")
    LAST_WALKERS.write_text(" ".join(names), encoding="utf-8")
    return names


def newest_session(root, since):
    found = [p.parent for p in Path(root).glob("*/session.json")] + \
            [p.parent for p in Path(root).glob("pilot/*/session.json")]
    found = [p for p in found if p.stat().st_mtime >= since]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def write_notes(session, condition, location, names):
    import json
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    path = session / "notes.txt"
    if not path.exists():
        path.write_text(NOTES.format(
            session=session.name, computer=meta.get("computer", ""), condition=condition, location=location,
            walkers=" ".join(names), start=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            walker_lines="".join(f"- {n}: 키     cm, 옷 색 \n" for n in names)), encoding="utf-8")
    return path


def push_changes(location):
    """현장에서 새로 정한 바닥 영역·카메라 설정을 올려서 다른 노트북도 같은 값을 쓰게 한다."""
    if shutil.which("git") is None:
        return
    files = [f"recorder/roi_{location}.json", "recorder/camera_settings.json"]
    changed = [line[3:] for line in git("status", "--porcelain", "--", *files).stdout.splitlines() if line.strip()]
    if not changed:
        return
    say("\n바뀐 파일: " + ", ".join(changed))
    say("다른 노트북에서도 같은 바닥 영역·카메라 설정을 쓰려면 깃허브에 올려야 합니다.")
    if not yes("지금 올릴까요?"):
        say("[주의] 올리지 않았습니다. 노트북을 바꾸기 전에 꼭 올리세요.")
        return
    git("add", "--", *files)
    r = git("commit", "-m", f"현장에서 {location} 바닥 영역·카메라 설정 갱신 ({datetime.date.today()})")
    r2 = git("push")
    if r2.returncode == 0:
        say("올렸습니다.")
    else:
        say("[주의] 올리지 못했습니다. 이 노트북에서 GitHub Desktop으로 Push 하세요.")
        say("       " + (r2.stderr.strip().splitlines() or [r.stdout.strip()])[-1])


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="촬영 시작 도우미")
    ap.add_argument("--source", help="시험용: 카메라 대신 동영상")
    ap.add_argument("--data-root", default=DATA_ROOT)
    a = ap.parse_args()
    py = sys.executable

    say("=" * 60)
    say("  모퉁이 그림자 촬영")
    say("  시작 전: 노트북 충전기 꽂기, 절전·화면 꺼짐 '안 함', 줌·카메라 앱 끄기")
    say("=" * 60)
    pull()
    label, condition, location, pilot = choose()
    names = walkers()
    roi = HERE / f"roi_{location}.json"
    if not roi.exists():
        if pilot:
            say(f"\n{location}의 바닥 영역이 아직 없어서, 녹화기가 켜지면 영역 지정 화면이 먼저 뜹니다.")
        else:
            say(f"\n[주의] {location}의 바닥 영역(roi_{location}.json)이 없습니다. 파일럿에서 정한 영역이 깃허브에 안 올라갔을 수 있습니다.")
            if not yes("새로 정하고 계속할까요? (같은 장소면 파일럿 노트북에서 먼저 올리는 게 좋습니다)", default=False):
                return 1

    if not a.source:
        say("\n카메라 점검 중(약 15초)...")
        r = subprocess.run([py, "-u", str(HERE / "probe_camera.py"), "ready", "--data-root", a.data_root], cwd=HERE,
                           stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            say("\n[멈춤] 점검에 실패했습니다. 위의 [실패] 이유를 고치고 다시 시작하세요.")
            return 1

    cmd = [py, "-u", str(HERE / "recorder.py"), "--location", location, "--condition", condition,
           "--walkers", *names, "--data-root", a.data_root] + (["--pilot"] if pilot else [])
    if condition in BRIGHT:
        cmd += ["--exposure", str(BRIGHT_EXPOSURE)]
    if a.source:
        cmd += ["--source", a.source]
    say(f"\n녹화기를 켭니다: {label}, 장소 {location}, 걷는 사람 {' '.join(names)}"
        + (f", 노출 {BRIGHT_EXPOSURE}(밝은 바닥)" if condition in BRIGHT else ""))
    say("녹화기 창에서: r 녹화 시작/끝, s 출발, x 무효, p 정지 스윕, d 교란, l 스탠드, c 노이즈, b 변화 화면 초기화, m 흑백/색, "
        "[ ] 노출(대기 중에만), q 끝내기")
    t0 = time.time() - 1
    subprocess.run(cmd, cwd=HERE, stdin=subprocess.DEVNULL)

    session = newest_session(a.data_root, t0)
    if session is None:
        say("\n저장된 세션이 없습니다.")
    else:
        say(f"\n저장 위치: {session}")
        import json
        if json.loads((session / "session.json").read_text(encoding="utf-8")).get("takes"):
            say("\n녹화 검사 중...")
            subprocess.run([py, "-u", str(HERE / "check_pilot.py"), "--session", str(session)], cwd=HERE,
                           stdin=subprocess.DEVNULL)
        else:
            say("녹화(r)한 기록이 없어 검사는 건너뜁니다.")
        notes = write_notes(session, condition + (" (파일럿)" if pilot else ""), location, names)
        say(f"\n메모 파일을 엽니다: {notes.name} (걷는 사람 키·옷 색, 행인, 카메라 건드림 등을 적고 저장)")
        if not a.source:
            os.startfile(notes)
            os.startfile(session)
        say("\n[잊지 말 것] 이 폴더를 통째로 외장하드에 복사하세요:")
        say(f"  {session}")
        if not pilot and condition not in ("E", "EL"):  # 빈 장면은 라벨링할 시행이 없다
            say("\n다음(이 노트북 recorder 폴더에서): 첫 노출 라벨링 -> " +
                ("B 분석" if condition == "B" else "분석"))
            say(f'  python label_tool.py --session "{session}" --labeler 이름')
            if condition == "B":
                say(f'  python analyze_b.py --session "{session}"')
    push_changes(location)
    return 0


if __name__ == "__main__":
    code = main()
    sys.exit(code)
