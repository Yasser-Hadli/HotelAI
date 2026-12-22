"""Verify the SHA-256 manifest for the imported Kaggle artifacts."""
import hashlib
import json
import argparse
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='artifacts/sha256-share.json', help='Fichier des empreintes à vérifier')
    args = parser.parse_args()
    manifest = json.loads((root / args.manifest).read_text(encoding='utf-8'))
    errors = []
    for name, expected in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            errors.append(f'Manquant ou chemin invalide : {name}')
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            errors.append(f'Empreinte différente : {name}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'{len(manifest)} fichiers importés vérifiés.')


if __name__ == '__main__':
    main()
