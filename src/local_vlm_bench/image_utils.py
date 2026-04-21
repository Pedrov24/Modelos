from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


def discover_images(
    image_dir: str | Path,
    recursive: bool,
    extensions: list[str],
    max_images: int | None = None,
) -> list[Path]:
    """Encontra as imagens elegiveis em ordem estavel para comparacoes repetiveis."""
    directory = Path(image_dir).expanduser().resolve()
    if not directory.exists():
        raise FileNotFoundError(f"Diretorio de imagens nao encontrado: {directory}")

    normalized = {extension.lower() for extension in extensions}
    iterator = directory.rglob("*") if recursive else directory.glob("*")
    images = [
        path.resolve()
        for path in iterator
        if path.is_file() and path.suffix.lower() in normalized
    ]
    images.sort()

    if max_images is not None:
        return images[:max_images]
    return images


def load_image(image_path: str | Path) -> Image.Image:
    """Abre a imagem, corrige orientacao EXIF e normaliza tudo para RGB."""
    path = Path(image_path).expanduser().resolve()
    with Image.open(path) as handle:
        image = ImageOps.exif_transpose(handle)
        return image.convert("RGB")
