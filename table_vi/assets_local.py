"""Optional cache for the official MetaDrive 0.4.3 release."""
from importlib.util import find_spec
from pathlib import Path
import hashlib,zipfile
root=Path(find_spec('metadrive').origin).parent
bundle=Path('md043.zip')
if bundle.exists():
    if hashlib.sha256(bundle.read_bytes()).hexdigest()!='4f0da9f5143a1258131c5b55f77bdf170c0f9bce8a9f18dd41b3678df779eac9':raise ValueError('Unexpected assets')
    with zipfile.ZipFile(bundle) as z:
        for n in z.namelist():
            if not n.startswith('assets/') or '..' in n.split('/'):raise ValueError(n)
        z.extractall(root)
    if (root/'assets/version.txt').read_text().strip()!='0.4.3':raise ValueError('Wrong assets')
    print('Verified MetaDrive 0.4.3 resources')
