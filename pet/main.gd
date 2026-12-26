extends Node2D

const Atlas = preload("res://atlas.gd")
const SHEET = preload("res://assets/spritesheet.png")
const ICON = preload("res://assets/galgyo-preview.png")
const SIZE := Vector2i(192, 208)
const SAVE := "user://desktop.cfg"
const ACTS := ["wave", "jump", "ask", "cheer", "think", "sad"]
const SCALES := [0.5, 0.625, 0.75, 1.0]
var pet := AnimatedSprite2D.new()
var menu := preload("res://pet_menu.gd").new()
var tray: StatusIndicator
var win: Window
var home: Vector2i
var zoom := 0
var roam := true
var follow := true
var pressed := false
var dragging := false
var start_mouse: Vector2i
var start_win: Vector2i
var action := "idle"
var elapsed := 0.0
var delay := 5.0
var travel := 0.0
var direction := 1
var last_mouse: Vector2i
var look_time := 0.0
var hulls := {}
var last_region := PackedVector2Array()
var pixels: Image
var verify := false
var facing_left := false

func _ready() -> void:
	win = get_window()
	win.transparent_bg = true
	win.transparent = true
	verify = "--verify" in OS.get_cmdline_user_args()
	if verify:
		_verify()
	pixels = SHEET.get_image()
	pet.centered = false
	pet.sprite_frames = Atlas.load_frames(SHEET)
	add_child(pet)
	pet.animation_finished.connect(_idle)
	pet.frame_changed.connect(_shape)
	add_child(menu)
	menu.build(pet.sprite_frames, ACTS, SCALES)
	menu.chosen.connect(_choose)
	menu.popup_hide.connect(func(): delay = 7.0)
	if DisplayServer.has_feature(DisplayServer.FEATURE_STATUS_INDICATOR):
		tray = StatusIndicator.new()
		tray.icon = ICON
		tray.tooltip = "咖喱狗 · 左键找回，右键菜单"
		tray.pressed.connect(_tray_click)
		add_child(tray)
	var cfg := ConfigFile.new()
	if not verify and cfg.load(SAVE) == OK:
		zoom = clampi(cfg.get_value("pet", "p2_zoom", 0), 0, SCALES.size() - 1)
		roam = cfg.get_value("pet", "roam", true)
		follow = cfg.get_value("pet", "follow", true)
	_resize()
	_reset()
	if cfg.has_section_key("pet", "home"):
		home = _limit(cfg.get_value("pet", "home"))
		win.position = home
	last_mouse = DisplayServer.mouse_get_position()
	_play("wave")

func _area() -> Rect2i:
	return DisplayServer.screen_get_usable_rect(win.current_screen)

func _limit(point: Vector2i) -> Vector2i:
	var screen := DisplayServer.get_screen_from_rect(Rect2i(point, win.size))
	var area := DisplayServer.screen_get_usable_rect(screen if screen >= 0 else win.current_screen)
	return point.clamp(area.position, area.end - win.size)

func _reset() -> void:
	var area := DisplayServer.screen_get_usable_rect(DisplayServer.get_primary_screen())
	home = area.end - win.size - Vector2i(85, 4)
	win.position = home
	_idle()

func _resize() -> void:
	pet.scale = Vector2.ONE * SCALES[zoom]
	win.size = Vector2i(Vector2(SIZE) * pet.scale)
	_shape()

func _save() -> void:
	if verify:
		return
	var cfg := ConfigFile.new()
	cfg.set_value("pet", "p2_zoom", zoom)
	cfg.set_value("pet", "home", home)
	cfg.set_value("pet", "roam", roam)
	cfg.set_value("pet", "follow", follow)
	cfg.save(SAVE)

# Pati's pass-through pattern, using a cached silhouette for each pose.
func _shape() -> void:
	if not pet.is_inside_tree() or DisplayServer.get_name() == "headless":
		return
	var region := PackedVector2Array()
	if not dragging:
		var tex := pet.sprite_frames.get_frame_texture(pet.animation, pet.frame) as AtlasTexture
		if not tex:
			return
		var key := Vector2i(tex.region.position)
		if not hulls.has(key):
			var points := PackedVector2Array()
			for y in range(0, SIZE.y, 3):
				for sign_x in [-1, 1]:
					for i in SIZE.x:
						var x := i if sign_x < 0 else SIZE.x - 1 - i
						if pixels.get_pixel(key.x + x, key.y + y).a > 0.2:
							points.append(Vector2(x + sign_x * 4, y - 4))
							points.append(Vector2(x + sign_x * 4, y + 4))
							break
			hulls[key] = Geometry2D.convex_hull(points)
		for point in hulls[key]:
			var pos: Vector2 = point
			if pet.flip_h:
				pos.x = SIZE.x - pos.x
			region.append(pos * pet.scale)
	if region != last_region:
		last_region = region
		DisplayServer.window_set_mouse_passthrough(region, win.get_window_id())

func _play(next: String) -> void:
	action = next
	elapsed = 0
	look_time = 0
	pet.flip_h = false
	if not dragging:
		win.position = home
	pet.stop()
	pet.play(next)
	_shape()

func _idle() -> void:
	delay = randf_range(6.0, 13.0)
	_play("idle")

func _look_at_cursor(cursor: Vector2i) -> void:
	# Measure elevation from the eyes, independently of the activation radius.
	var aim := Vector2(cursor - home) - Vector2(96, 74) * pet.scale
	var degrees := rad_to_deg(Vector2(absf(aim.x), aim.y).angle())
	if absf(aim.x) > 12 * pet.scale.x:
		facing_left = aim.x < 0
	# The atlas runs clockwise from straight up. Pose 15 actually looks down.
	var index := 0
	if degrees >= 66:
		index = 8
	elif degrees >= 35:
		index = 9
	elif degrees >= 15:
		index = 5
	elif degrees >= -15:
		index = 4
	elif degrees >= -35:
		index = 2
	elif degrees >= -62:
		index = 1
	pet.flip_h = facing_left and index != 0 and index != 8
	if index == 9:
		pet.flip_h = not facing_left
	pet.animation = "look_a" if index < 8 else "look_b"
	pet.pause()
	pet.frame = index % 8
	_shape()

func _process(dt: float) -> void:
	if menu.visible:
		return
	var mouse := DisplayServer.mouse_get_position()
	if pressed:
		if not Input.is_mouse_button_pressed(MOUSE_BUTTON_LEFT) and not verify:
			_release()
		else:
			_drag(mouse)
		return
	elapsed += dt
	if action == "jump":
		var t := clampf(elapsed / 0.675, 0, 1)
		win.position = _limit(home - Vector2i(0, roundi(4 * t * (1 - t) * win.size.y * 0.4)))
	elif action == "walk":
		var x := start_win.x + direction * roundi(minf(travel, elapsed * 72.0))
		home = _limit(Vector2i(x, home.y))
		win.position = home
		if elapsed * 72.0 >= travel:
			_idle()
	elif action == "idle":
		delay -= dt
		var delta := Vector2(mouse - home) - Vector2(win.size) / 2
		var eyes := Vector2(mouse - home) - Vector2(96, 74) * pet.scale
		if mouse != last_mouse and follow and delta.length() < 320 and eyes.length() > 14 * pet.scale.x:
			look_time = 0.7
			_look_at_cursor(mouse)
		elif look_time > 0:
			look_time -= dt
			if look_time <= 0:
				pet.flip_h = false
				pet.play("idle")
				_shape()
		elif delay <= 0 and roam:
			if randf() < 0.5:
				_walk()
			else:
				_play(["ask", "think", "wave"].pick_random())
	last_mouse = mouse

func _walk() -> void:
	var area := _area()
	start_win = home
	travel = randf_range(65, 155)
	direction = [-1, 1].pick_random()
	if home.x + direction * travel < area.position.x or home.x + win.size.x + direction * travel > area.end.x:
		direction *= -1
	_play("right" if direction > 0 else "left")
	action = "walk"

func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		if event.button_index == MOUSE_BUTTON_RIGHT and event.pressed and not pressed:
			_popup()
		elif event.button_index == MOUSE_BUTTON_LEFT:
			if event.pressed:
				pressed = true
				start_mouse = DisplayServer.mouse_get_position()
				start_win = win.position
			elif pressed:
				_release()

func _drag(mouse: Vector2i) -> void:
	var offset := mouse - start_mouse
	if not dragging and offset.length() < 5:
		return
	dragging = true
	win.position = start_win + offset
	var facing := "left" if offset.x < 0 else "right"
	if action != facing:
		_play(facing)
	_shape()

func _release() -> void:
	pressed = false
	if dragging:
		dragging = false
		home = _limit(win.position)
		_idle()
		_save()
	else:
		_play("jump" if action == "cheer" else "cheer")

func _tray_click(button: int, _point: Vector2i) -> void:
	if button == MOUSE_BUTTON_LEFT:
		_reset()
		_play("wave")
	else:
		_popup()

func _popup() -> void:
	if not menu.visible:
		_idle()
		menu.show_beside(Rect2i(win.position, win.size), _area(), roam, follow, zoom)

func _choose(id: int) -> void:
	if id == 32:
		return
	if id < ACTS.size():
		_play(ACTS[id])
		return
	match id:
		10:
			roam = not roam
			_idle()
		11:
			follow = not follow
			_idle()
		20, 21, 22, 23:
			var bottom := home + win.size
			zoom = id - 20
			_resize()
			home = _limit(bottom - win.size)
			_idle()
		30:
			_reset()
		31:
			get_tree().quit()
	_save()

func _verify() -> void:
	await get_tree().process_frame
	var default_ok: bool = win.size == Vector2i(96,104) and zoom == 0 and menu.buttons[21].text == "62.5%"
	var count := 0
	for anim in pet.sprite_frames.get_animation_names():
		for f in pet.sprite_frames.get_frame_count(anim):
			var frame := pet.sprite_frames.get_frame_texture(anim, f) as AtlasTexture
			if pixels.get_region(Rect2i(frame.region)).get_used_rect().size == Vector2i.ZERO:
				get_tree().quit(2)
				return
			count += 1
	pressed = true
	start_mouse = home
	start_win = home
	_drag(home - Vector2i(30, 40))
	var moved := dragging and action == "left" and win.position != home
	_release()
	_choose(23)
	_walk()
	_process(3.0)
	var walked := action == "idle"
	_choose(1)
	await get_tree().create_timer(1.2).timeout
	var ok := default_ok and count == 74 and moved and walked and action == "idle" and win.size == SIZE
	for scale_id in SCALES.size():
		_choose(20 + scale_id)
		ok = ok and win.size == [Vector2i(96,104), Vector2i(120,130), Vector2i(144,156), SIZE][scale_id]
		var eyes := home + Vector2i(Vector2(96, 74) * pet.scale)
		for side in [-1, 0, 1]:
			_look_at_cursor(eyes + Vector2i(side * 120, -120))
			ok = ok and pet.animation == &"look_a" and pet.frame == absi(side) and pet.flip_h == (side < 0)
		var screen := Rect2i(-1366, 0, 1366, 728)
		for origin in [screen.position, screen.end - win.size, screen.get_center()]:
			var rect := Rect2i(origin, win.size)
			var popup_rect := menu.placement(rect, screen)
			ok = ok and screen.encloses(popup_rect) and not popup_rect.intersects(rect)
	_choose(20)
	if DisplayServer.get_name() != "headless":
		_play("idle")
		await RenderingServer.frame_post_draw
		var capture := win.get_texture().get_image()
		var directory := OS.get_executable_path().get_base_dir()
		capture.save_png(directory.path_join("pet-check.png"))
		ok = ok and capture.get_pixel(0, 0).a < 0.1 and capture.get_pixel(48, 46).a > 0.9
		_popup()
		await get_tree().create_timer(0.4).timeout
		var menu_rect := Rect2i(menu.position, menu.size)
		print("Menu: ", menu_rect, " pet: ", Rect2i(win.position, win.size))
		ok = ok and menu.visible and _area().encloses(menu_rect) and not menu_rect.intersects(Rect2i(win.position, win.size))
		menu.get_texture().get_image().save_png(directory.path_join("pet-menu.png"))
		menu.hide()
	print("PET VERIFY ", ok, " frames=", count, " drag=", moved, " walk=", walked, " state=", action, " size=", win.size)
	get_tree().quit(0 if ok else 1)
