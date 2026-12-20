import json
import shutil
from pathlib import Path


def mount(source: Path, dest: Path):
    project = json.loads((source / "antt-project.json").read_text())
    project["mounts"] = {
        name: str((source / path).resolve()) for name, path in project["mounts"].items()
    }
    shutil.copytree(source / "src", dest / "src")
    return project


def frontend(compiler: Path, build: Path) -> dict[str, str]:
    driver = build / "scalar"
    reference = build / "reference"
    scalar = mount(compiler, driver)
    mounts = scalar["mounts"]
    project = mount(Path(mounts["RattleReference"]), reference)
    mounts["RattleReference"] = str(reference)
    (driver / "antt-project.json").write_text(json.dumps(scalar))
    (reference / "antt-project.json").write_text(json.dumps(project))
    src = reference / "src"
    shutil.copyfile(compiler / "Darwin.antt", src / "Darwin.antt")
    with (src / "Lib.antt").open("a") as f:
        f.write("\npub mod Darwin\n")
    for module in ("Program/Definitions", "Program/Linking", "Encoding/Constants"):
        path = src / (module + ".antt")
        text = path.read_text()
        target = "from RattleLanguage.Target use x86_64"
        if target not in text:
            raise ValueError(f"target import changed in {module}")
        path.write_text(
            text.replace(
                target, "from RattleReference.Darwin use darwin_arm64"
            ).replace("x86_64", "darwin_arm64")
        )
    for path in src.rglob("*.antt"):
        if "x86_64" in path.read_text():
            raise ValueError(f"unbound target in {path}")
    return {"Scalar": str(driver), "RattleReference": str(reference)}
