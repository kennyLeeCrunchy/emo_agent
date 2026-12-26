extends RefCounted

# Pati, scripts/packs/pack_loader.gd (MIT, see NOTICE.txt).
static func build_sprite_frames(info: Dictionary, texture: Texture2D) -> SpriteFrames:
	var fs: Array = info.get("frame_size", [96, 96])
	var w := int(fs[0])
	var h := int(fs[1])
	var frames := SpriteFrames.new()
	frames.remove_animation("default")
	var anims: Dictionary = info.animations
	for name in anims:
		var a: Dictionary = anims[name]
		frames.add_animation(name)
		frames.set_animation_speed(name, float(a.get("fps", 6)))
		frames.set_animation_loop(name, bool(a.get("loop", true)))
		for i in int(a.frames):
			var atlas := AtlasTexture.new()
			atlas.atlas = texture
			atlas.region = Rect2(i * w, int(a.row) * h, w, h)
			frames.add_frame(name, atlas)
	return frames

static func load_frames(texture: Texture2D) -> SpriteFrames:
	var animations := {}
	# Original Galgyo row, number of occupied cells, milliseconds per frame.
	var rows := [
		["idle", 7, 180], ["right", 8, 105], ["left", 8, 105],
		["wave", 4, 160], ["jump", 5, 135], ["sad", 8, 170],
		["ask", 6, 190], ["cheer", 6, 145], ["think", 6, 165],
		["look_a", 8, 150], ["look_b", 8, 150]
	]
	for row in rows.size():
		var spec: Array = rows[row]
		animations[spec[0]] = {"row":row, "frames":spec[1], "fps":1000.0 / spec[2], "loop":row < 3}
	return build_sprite_frames({"frame_size":[192,208], "animations":animations}, texture)
