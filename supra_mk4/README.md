# Supra MK4 (A80) in Blender

A detailed model of the 1993-2002 Supra, generated entirely by the Python in `src/`.

| | |
|---|---|
| `supra_mk4.blend` | Stock car: 293 mesh parts, about 1.85 million faces, real-world scale in metres |
| `supra_mk4_widebody.blend` | Wide-body version: 532 mesh parts, about 2.3 million faces |
| `renders/`, `renders/widebody/` | Finished pictures of each |
| `supra_mk4_build.mp4` | Stock car video: progress stills, part-by-part assembly, full turn |
| `supra_mk4_widebody.mp4` | Wide-body video: engine in, kit bolted on, lights up, full turn |
| `src/` | The generator |

## The stock car

- **Body**: hood, doors, front fenders, hatch, bumpers and shell are separate panels with 4 mm shut lines and folded edges
- **Glass**: windshield, door, quarter and rear glass, with black borders and seals
- **Lights**: projector and reflector headlights, fog lights, indicators, four round lamps each side at the rear
- **Wheels**: 17-inch five-spoke wheels, 235/45 and 255/40 tyres with cut tread and sidewall lettering, vented discs, calipers
- **Cabin**: left-hand-drive dash, working-scale gauges, radio, vents, steering wheel, six-speed shifter, pedals, seats, belts, door cards
- **Underneath**: floor, exhaust, silencer, propeller shaft, differential, springs and arms

The stock car has no engine: the hood is a separate panel, but the bay under it is empty. Neither car carries maker's badges.

## The wide-body version

An original kit, not a copy of a commercial one. It measures 4707 x 1993 x 1340 mm without the mirrors.

- **Arches**: shaped to the body and bolted on; the car is 178 mm wider overall than the stock model (1993 against 1815 mm)
- **Aero**: splitter with tie rods and fences, two canards a side, side skirts, diffuser with three fins and an end plate a side, ducktail, two-element wing on swan-neck mounts, vented carbon hood
- **Lights**: ringed projectors with a light blade and a broken upper line in front; LED rings and a light bar at the back
- **Wheels**: 19-inch split-spoke wheels with a polished lip, 275/30 and 305/30 tyres, drilled discs, six- and four-piston calipers
- **Engine**: turbocharged straight-six with header, intercooler, radiator, brake booster, battery and wiring
- **Cabin**: carbon bucket seats, four-point harnesses, roll cage, flat-bottomed wheel, three extra gauges

To open the hood, rotate the `Hood hinge` empty about Y (62 degrees in the engine picture). The lamps are the materials
whose names start with `LED`; their Emission Strength sets the brightness.

## Collections

`Body`, `Glass`, `Lights`, `Trim`, `Wheels`, `Interior`, `Underbody`, `Studio`, and `Engine` in the wide-body file. Each wheel hangs from an empty
(`Wheel front R` and so on), so rotate the empty to spin it. To recolour the car, edit the `Renaissance red` material.
Cameras for every picture are in `Studio`.

## Rebuild

```
pip install bpy scikit-image pillow
python src/build.py supra_mk4.blend --res 0.008
python src/build.py supra_mk4_widebody.blend --kit
python src/animate.py supra_mk4.blend frames/
```

`--res` is the body grid spacing in metres; 0.012 builds faster for test renders.

## Accuracy

Wheelbase (2550 mm), length (4515 mm), height (1275 mm), track (1520/1525 mm) and tyre sizes follow published
figures for the stock car. Panel shapes, lamps and the cabin were drawn by eye, not traced from drawings or scans.
