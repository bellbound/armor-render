# Skyrim Actor Renderer

Draws Skyrim armors, clothes, hair and bodies without starting the game, and measures what they cover.

- Reads a Mod Organizer 2 instance or the game's `Data` folder as the game does: load order, loose files, archives, texture sets, weights.
- Dresses the load order's own body, drawn as a grey mannequin. Cloth and hair with SMP physics are settled first. Any `.hkx` animation can be the pose.
- Never changes a game file, and writes only the picture you ask for.

Skyrim SE, AE and VR on Windows, any graphics card with OpenGL 3.3. You need the game: nothing of it is in here. Children's clothes are refused.

## Use

A command line program, `armor-render`. Unpack the zip anywhere and open a terminal in that folder; PowerShell wants `.\armor-render`. It is not signed, so
Windows may warn at the first start.

```
armor-render draw --instance D:\MO2 --armor "Skyrim.esm|0x12E46" --out iron.png
armor-render draw --data "D:\Steam\steamapps\common\Skyrim Special Edition\Data" --mod D:\Downloads\MyArmor --mesh armor\mine\cuirass_1.nif --slots 32 --out mine.png
armor-render draw --instance D:\MO2 --armor "Skyrim.esm|0x12E46" --pose D:\poses\stand.hkx@2.5 --views front,side,45:20 --out pose.png
armor-render measure --instance D:\MO2 --armor "Skyrim.esm|0x12E46" --sex male
```

An armor is named by the plugin that defines it and its id without the first two digits (xEdit shows both). Several `--armor` and `--mesh` are worn
together. `armor-render draw --help` lists every option. A mistake is explained on stderr and gives exit code 1, a wrong option 2.

## Many pictures: `armor-render serve`

Reading a large load order takes seconds, so this mode stays open. It takes one JSON object per line on stdin (UTF-8) and answers with one line each on
stdout, in the same order. Send several ahead: files are read for the next ones while one is drawn. It ends when stdin closes. Messages for people go to stderr.

```
> armor-render serve --instance D:\MO2
< {"ready":true,"protocol":1,"version":"1.0.2","measuring":2,"card":"..."}
> {"id":1,"armor":"Skyrim.esm|0x12E46","sex":"female","out":"D:\\pictures\\1.png","measure":true}
< {"id":1,"ok":true,"sex":"female","look":"f3b0...","lost":[],"missing":[],"files":[...],"out":"D:\\pictures\\1.png","measurement":{...}}
> {"id":2,"mesh":"armor/none.nif"}
< {"id":2,"ok":false,"error":"mesh not found: meshes/armor/none.nif"}
```

| request | |
|---|---|
| `id` | anything; comes back in the answer |
| `armor` | `"Plugin.esp\|0x123"`, or a list |
| `mesh` | a path below `Data`, or a list; with `slots` (`[32, 34]`), else the slots the mesh names itself |
| `parts` | full control: `[{"mesh", "slots", "swaps": [{"shape", "index", "textures": [eight paths or null]}]}]` |
| `sex` | `"female"` or `"male"` |
| `pose` | an `.hkx` file, on disk or below `Data`; `@2.5` behind it for that second |
| `tint` | hair colour `[r, g, b]`, 0 to 1 |
| `figure` | `true`: from head to toe |
| `out` | full path of the picture, `.png`, `.jpg` or `.webp`; its folder has to exist |
| `png` | `true`: the picture in the answer, base64 |
| `width`, `height` | of the whole picture, 16 to 4096; 1024 x 768 |
| `views` | `["front", "back", "side", [degrees around, degrees from above]]` |
| `measure` | `true`: a `measurement` in the answer |

| answer | |
|---|---|
| `ok`, `error` | whether it worked, or why not |
| `look` | the same text for the same meshes, textures and sex |
| `lost`, `missing` | textures that were not found; why meshes were left out |
| `files` | everything the picture was made from, to notice when it is out of date |

A newer `protocol` means that old requests may no longer work, a newer `measuring` that measurements hold more or other numbers.

## Measurement

Shares are 0 to 1.

| | |
|---|---|
| `geometry`, `topology`, `texture` | 16 hex digits each. Same mesh; same piece whatever body it was fitted to; same textures |
| `covered`, `parts` | covered share of each region of the body, and of finer parts, seen from the front and from behind |
| `exposure` | bare share of the regions the piece claims |
| `bare` | how much of single spots shows |
| `places` | where on the body the piece sits |
| `cover` | chest, front and back: bare share with see-through cloth counted as there (`any`) or not (`opaque`); `loose`: under swinging cloth; `under`: bare without it; `swung`: bare when it swings |
| `fit` | `tight`: share of the cloth on the skin; `off`: middle distance to it; `arch`: how high a sole rises (heels) |
| `has_physics`, `glows` | |
| `colors` | `[red, green, blue, share]`, the largest first; only together with a picture |

Poses, tint and `figure` change the picture, never the measurement.

## From Python

```python
from armor_render.draw import Renderer
from armor_render.files import Files
from armor_render.model import FEMALE
from armor_render.records import Armory

files = Files.instance("D:/MO2")                     # anything with read(path below Data) -> bytes or None will do for Renderer
look = Armory(files).look("Skyrim.esm|0x12E46", FEMALE)
renderer = Renderer(files)
renderer.picture(look, 1024, 768).save("iron.png")
for done in renderer.many([look]):                   # the fast way for many: done.picture, done.measurement, done.error
    print(done.measurement.covered)
```

On a PC with two graphics cards Windows runs Python on the weak one. `armor_render.card.again` starts it again on the strong one; the exe asks for it by itself.

## Build and test

```
pwsh build/build.ps1                                 # dist/Skyrim-Actor-Renderer-<version>.zip
pip install -e .[dev]
pytest                                               # needs no game: the tests make their own small meshes
$env:ARMOR_RENDER_EXE = "...\armor-render.exe"; pytest tests/test_program.py      # the built program
```

The build needs Visual Studio's C++ tools, for the exe's request for the strong graphics card; `-StockBootloader` does without.

## Licence

GPL-3.0-or-later, see `LICENSE`. Animation files are read with code of [PyNifly](https://github.com/BadDogSkyrim/PyNifly); all used work is listed in
`THIRD-PARTY.md`. Not made or endorsed by Bethesda.
