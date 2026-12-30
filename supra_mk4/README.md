# Supra MK4 (A80) in Blender

A detailed model of the 1993-2002 Supra, generated entirely by the Python in `src/`.

| | |
|---|---|
| `supra_mk4.blend` | The model: 293 mesh parts, about 1.85 million faces, real-world scale in metres |
| `renders/` | Finished pictures |
| `supra_mk4_build.mp4` | Build video: progress stills, part-by-part assembly, full turn |
| `src/` | The generator |

## What is modelled

- **Body**: hood, doors, front fenders, hatch, bumpers and shell are separate panels with 4 mm shut lines and folded edges
- **Glass**: windshield, door, quarter and rear glass, with black borders and seals
- **Lights**: projector and reflector headlights, fog lights, indicators, four round lamps each side at the rear
- **Wheels**: 17-inch five-spoke wheels, 235/45 and 255/40 tyres with cut tread and sidewall lettering, vented discs, calipers
- **Cabin**: left-hand-drive dash, working-scale gauges, radio, vents, steering wheel, six-speed shifter, pedals, seats, belts, door cards
- **Underneath**: floor, exhaust, silencer, propeller shaft, differential, springs and arms

There is no engine: the hood is a separate panel, but the bay under it is empty. The car carries no maker's badges.

## Collections

`Body`, `Glass`, `Lights`, `Trim`, `Wheels`, `Interior`, `Underbody`, `Studio`. Each wheel hangs from an empty
(`Wheel front R` and so on), so rotate the empty to spin it. To recolour the car, edit the `Renaissance red` material.
Cameras for every picture are in `Studio`.

## Rebuild

```
pip install bpy scikit-image pillow
python src/build.py supra_mk4.blend --res 0.008
python src/animate.py supra_mk4.blend frames/
```

`--res` is the body grid spacing in metres; 0.012 builds faster for test renders.

## Accuracy

Wheelbase (2550 mm), length (4515 mm), height (1275 mm), track (1520/1525 mm) and tyre sizes follow published
figures. Panel shapes, lamps and the cabin were drawn by eye, not traced from drawings or scans.
