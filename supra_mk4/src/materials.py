"""Shared materials."""
import bpy


def principled(name, color, rough=.4, metal=0., **kw):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    for k, v in kw.items():
        b.inputs[k.replace('_', ' ')].default_value = v
    m.diffuse_color = (*color, 1)
    return m


def glass(name, tint, alpha):
    """Thin architectural glass: clear straight through, reflective at an angle.
    Avoids refraction so the cabin stays bright and renders stay clean."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    gl = nt.nodes.new('ShaderNodeBsdfGlossy')
    fr = nt.nodes.new('ShaderNodeFresnel')
    fr.inputs['IOR'].default_value = 1.5
    tr.inputs['Color'].default_value = (*[c * alpha for c in tint], 1)
    gl.inputs['Roughness'].default_value = .0
    nt.links.new(fr.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    m.diffuse_color = (.1, .12, .13, .4)
    return m


def paint(name, color):
    """Solid red under clear coat with a faint metallic fleck."""
    m = principled(name, color, .34, .0, Coat_Weight=1.0, Coat_Roughness=.015, Coat_IOR=1.55)
    return m


def lamp(name, color, rough=.12, emit=0.):
    m = principled(name, color, rough, 0, Coat_Weight=1.0, Coat_Roughness=.03)
    if emit:
        b = m.node_tree.nodes['Principled BSDF']
        b.inputs['Emission Color'].default_value = (*color, 1)
        b.inputs['Emission Strength'].default_value = emit
    return m


def bump_noise(m, scale, strength, dist=.0004):
    nt = m.node_tree
    b = nt.nodes['Principled BSDF']
    n = nt.nodes.new('ShaderNodeTexNoise')
    n.inputs['Scale'].default_value = scale
    n.inputs['Detail'].default_value = 3
    c = nt.nodes.new('ShaderNodeTexCoord')
    k = nt.nodes.new('ShaderNodeBump')
    k.inputs['Strength'].default_value = strength
    k.inputs['Distance'].default_value = dist
    nt.links.new(c.outputs['Object'], n.inputs['Vector'])
    nt.links.new(n.outputs[0], k.inputs['Height'])
    nt.links.new(k.outputs[0], b.inputs['Normal'])
    return m


def carbon(name, rough=.22, coat=1.0, cell=.0042):
    """2x2 twill weave from object coordinates, box-projected by surface normal."""
    m = principled(name, (.012, .012, .013), rough, 0, Coat_Weight=coat, Coat_Roughness=.03)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    b = N['Principled BSDF']
    tc, geo = N.new('ShaderNodeTexCoord'), N.new('ShaderNodeNewGeometry')
    sp, sn = N.new('ShaderNodeSeparateXYZ'), N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Object'], sp.inputs[0])
    L.new(geo.outputs['Normal'], sn.inputs[0])

    def op(o, a, c=None):
        n = N.new('ShaderNodeMath')
        n.operation = o
        for i, q in enumerate((a, c)):
            if q is None:
                continue
            if isinstance(q, (int, float)):
                n.inputs[i].default_value = q
            else:
                L.new(q, n.inputs[i])
        return n.outputs[0]
    ab = [op('ABSOLUTE', sn.outputs[i]) for i in range(3)]
    x, y, z = (sp.outputs[i] for i in range(3))
    # pick the plane the surface faces: top uses (x, y), sides (x, z), ends (y, z)
    ends = op('GREATER_THAN', ab[0], op('MAXIMUM', ab[1], ab[2]))
    top = op('GREATER_THAN', ab[2], op('MAXIMUM', ab[0], ab[1]))
    mixv = lambda k, p, q: op('ADD', op('MULTIPLY', k, p), op('MULTIPLY', op('SUBTRACT', 1.0, k), q))
    u, v = mixv(ends, y, x), mixv(top, y, z)
    iu, iv = op('FLOOR', op('DIVIDE', u, cell)), op('FLOOR', op('DIVIDE', v, cell))
    k = op('MODULO', op('ADD', op('MODULO', op('ADD', iu, iv), 4.0), 4.0), 4.0)
    over = op('LESS_THAN', k, 1.5)
    fu, fv = op('PINGPONG', op('DIVIDE', u, cell), .5), op('PINGPONG', op('DIVIDE', v, cell), .5)
    crown = mixv(over, fu, fv)
    val = op('ADD', op('MULTIPLY', over, .030), op('MULTIPLY', crown, .022))
    cc = N.new('ShaderNodeCombineColor')
    for i in range(3):
        L.new(op('ADD', val, .006), cc.inputs[i])
    L.new(cc.outputs[0], b.inputs['Base Color'])
    L.new(op('ADD', op('MULTIPLY', over, .20), rough), b.inputs['Roughness'])
    return m


def emitter(name, color, strength, base=None):
    m = principled(name, base or color, .3)
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Emission Color'].default_value = (*color, 1)
    b.inputs['Emission Strength'].default_value = strength
    return m


def heat_tint(name):
    """Titanium that turns gold, purple and blue toward the outlet (object X)."""
    m = principled(name, (.5, .5, .5), .22, 1)
    nt = m.node_tree
    tc, sp, mr, cr = (nt.nodes.new('ShaderNode' + n) for n in ('TexCoord', 'SeparateXYZ', 'MapRange', 'ValToRGB'))
    mr.inputs['From Min'].default_value, mr.inputs['From Max'].default_value = 3.50, 3.630
    el = cr.color_ramp.elements
    el[0].position, el[0].color = 0, (.46, .44, .42, 1)
    el[1].position, el[1].color = 1, (.10, .22, .62, 1)
    for q, c in ((.35, (.55, .38, .14, 1)), (.58, (.42, .10, .30, 1)), (.78, (.12, .10, .55, 1))):
        e = el.new(q)
        e.color = c
    nt.links.new(tc.outputs['Object'], sp.inputs[0])
    nt.links.new(sp.outputs[0], mr.inputs[0])
    nt.links.new(mr.outputs[0], cr.inputs[0])
    nt.links.new(cr.outputs[0], nt.nodes['Principled BSDF'].inputs['Base Color'])
    return m


def kit():
    """Extra materials for the wide-body version."""
    P = principled
    return dict(
        carbon=carbon('Gloss carbon'),
        satin_carbon=P('Satin carbon', (.014, .014, .015), .34, 0, Coat_Weight=.3, Coat_Roughness=.2),
        titanium=P('Titanium', (.50, .48, .46), .26, 1),
        burnt_titanium=heat_tint('Burnt titanium'),
        wheel_bronze=P('Wheel bronze', (.36, .20, .085), .27, 1, Coat_Weight=.7, Coat_Roughness=.06),
        caliper_kit=P('Caliper gold', (.78, .44, .04), .28, .15, Coat_Weight=1.0, Coat_Roughness=.05),
        tyre_white=P('Tyre white lettering', (.62, .62, .60), .55),
        led_white=emitter('LED white', (.86, .93, 1.0), 7.0),
        led_soft=emitter('LED projector', (.62, .80, 1.0), 4.5),
        led_red=emitter('LED red', (1.0, .012, .010), 5.0, (.5, .004, .004)),
        led_red_dim=emitter('LED red cells', (1.0, .012, .010), 1.1, (.4, .004, .004)),
        harness=P('Harness red', (.42, .008, .012), .7),
        suede=bump_noise(P('Suede', (.020, .020, .022), .92), 900, .35, .0004),
        suede_red=bump_noise(P('Suede red', (.30, .008, .012), .90), 900, .35, .0004),
        cage=P('Cage paint', (.50, .50, .52), .30, .4, Coat_Weight=.8),
        crackle=bump_noise(P('Crackle red', (.36, .006, .010), .50), 260, .9, .0012),
        cast=bump_noise(P('Cast aluminium', (.40, .40, .41), .46, 1), 300, .35, .0006),
        turbine=P('Turbine housing', (.20, .13, .10), .55, .9),
        silicone=P('Silicone hose', (.010, .012, .016), .42, 0, Coat_Weight=.3),
        ceramic=P('Ceramic header', (.33, .32, .31), .42, .9),
        belt_rubber=P('Drive belt', (.010, .010, .010), .7),
        bottle=P('Fluid bottle', (.70, .70, .64), .30, 0, Transmission_Weight=.35),
        bay=P('Engine bay paint', (.26, .005, .010), .38, 0, Coat_Weight=.7),
    )


def make():
    P = principled
    return dict(
        paint=paint('Renaissance red', (.40, .006, .012)),
        glass=glass('Windshield glass', (.93, 1.0, .97), .90),
        glass_tint=glass('Side glass', (.80, .90, .86), .72),
        lens=glass('Clear lens', (1, 1, 1), .97),
        bulb_glass=P('Lamp glass', (.95, .97, 1), .02, 0, Transmission_Weight=1.0, IOR=1.45),
        frit=P('Glass border', (.004, .004, .005), .06, 0),
        rubber=P('Rubber', (.013, .013, .013), .62),
        void=P('Shadow', (.0025, .0025, .0025), .9),
        liner=P('Wheel well liner', (.010, .010, .010), .85),
        black_gloss=P('Gloss black', (.006, .006, .006), .08, 0, Coat_Weight=.6),
        black_satin=P('Satin black', (.012, .012, .012), .38),
        black_plastic=bump_noise(P('Moulded black plastic', (.016, .016, .017), .52), 900, .25),
        amber=lamp('Amber lens', (.85, .20, .005)),
        red_lens=lamp('Red marker lens', (.42, .003, .004)),
        lamp_red=lamp('Tail lamp red', (.50, .004, .006), emit=.10),
        lamp_amber=lamp('Indicator amber', (.90, .24, .008), emit=.05),
        lamp_clear=lamp('Reverse lamp', (.74, .76, .78)),
        lamp_black=P('Lamp housing', (.022, .022, .024), .30, .2),
        reflector=P('Reflector', (.92, .92, .93), .05, 1),
        reflector_soft=P('Soft reflector', (.55, .56, .58), .28, 1),
        amber_reflector=P('Amber reflector', (.95, .42, .06), .12, 1),
        chrome=P('Chrome', (.90, .90, .91), .06, 1),
        chrome_dark=P('Dark chrome', (.32, .32, .34), .16, 1),
        mirror=P('Mirror glass', (.85, .88, .90), .01, 1),
        alloy=P('Wheel silver', (.70, .71, .73), .25, 1, Coat_Weight=.8, Coat_Roughness=.05),
        alloy_dark=P('Wheel cap', (.42, .42, .44), .28, 1),
        tyre=bump_noise(P('Tyre rubber', (.017, .017, .017), .66), 700, .12),
        tyre_text=P('Tyre lettering', (.028, .028, .028), .45),
        disc=P('Brake disc', (.48, .47, .46), .30, 1, Anisotropic=.6),
        iron=P('Cast iron', (.085, .082, .080), .55, .8),
        caliper=P('Caliper', (.40, .41, .43), .42, .8),
        steel=P('Stainless steel', (.42, .41, .40), .36, 1),
        alu=P('Aluminium', (.56, .57, .58), .38, 1),
        spring=P('Spring', (.05, .05, .055), .4, .3),
        plate=P('Plate', (.86, .86, .84), .35, 0, Coat_Weight=.4),
        plate_ink=P('Plate ink', (.02, .05, .03), .4),
        leather=bump_noise(P('Black leather', (.034, .032, .032), .44), 420, .35, .0006),
        leather_insert=bump_noise(P('Seat insert', (.060, .058, .060), .75), 1600, .5, .0004),
        dash=bump_noise(P('Dash grain', (.036, .036, .038), .58), 1100, .35),
        dash_soft=P('Console satin', (.050, .050, .054), .36),
        carpet=bump_noise(P('Carpet', (.032, .032, .034), .95), 1500, .9, .001),
        headliner=P('Headliner', (.13, .13, .13), .9),
        screen=P('Screen', (.006, .007, .008), .05),
        dial=P('Dial face', (.008, .008, .008), .5),
        dial_ink=lamp('Dial markings', (.90, .90, .86), .5, .5),
        needle=lamp('Needle', (.95, .16, .02), .4, .8),
        stitch=P('Stitching', (.16, .16, .16), .8),
        belt=P('Seat belt', (.02, .02, .02), .75),
    )
