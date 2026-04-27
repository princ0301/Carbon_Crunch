import gdown
from pathlib import Path
 

FOLDER_ID = "1RNoCZI-MTXn1LqHAKBWJdOz_jhsSmdKF"
OUTPUT_DIR = Path("data/raw")
FOLDER_URL = f"https://drive.google.com/drive/folders/{FOLDER_ID}"
SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def flatten_downloaded_images(output_dir: Path) -> list[Path]:
    images = [
        p for p in output_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED
    ]

    moved_images = []
    for image_path in images:
        if image_path.parent == output_dir:
            moved_images.append(image_path)
            continue

        destination = output_dir / image_path.name
        if destination.exists():
            raise FileExistsError(
                f"Cannot move {image_path} because {destination} already exists."
            )

        image_path.replace(destination)
        moved_images.append(destination)

    # Clean up leftover empty directories created by the folder download.
    for directory in sorted(
        [p for p in output_dir.rglob("*") if p.is_dir()],
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        if not any(directory.iterdir()):
            directory.rmdir()

    return moved_images
 

def download_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
 
    print("Receipt Dataset Downloader")
    print(f"Source : {FOLDER_URL}")
    print(f"Target : {OUTPUT_DIR}")
    print()

    print("Downloading from Google Drive folder...")

    try:
        gdown.download_folder(
            url=FOLDER_URL,
            output=str(OUTPUT_DIR),
            quiet=False,
            use_cookies=False,
            remaining_ok=True,
            resume=True,
        )
    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}")
        print("\nTry manual download:")
        print(f"  1. Open: {FOLDER_URL}")
        print(f"  2. Download all as ZIP")
        print(f"  3. Extract into: {OUTPUT_DIR}/")
        return False

    images = flatten_downloaded_images(OUTPUT_DIR)

    print()
    print(f"Download complete!")
    print(f"Images found : {len(images)}")
    print(f"Location : {OUTPUT_DIR}")

    for img in images:
        print(f" - {img.name}")

    return True

if __name__ == "__main__":
    download_dataset()
