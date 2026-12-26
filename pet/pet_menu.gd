extends Popup

signal chosen(id: int)

const PANEL := Vector2i(268, 340)
const GAP := 10
const INK := Color("422e25")
const MUTED := Color("795f50")
const GOLD := Color("ffcc64")
const PAPER := Color("fffaf0")
const PALE := Color("f4ebdc")
var buttons := {}
var body := Panel.new()

# Screen coordinates, including monitors left of the primary desktop.
static func placement(pet: Rect2i, area: Rect2i) -> Rect2i:
	var left := pet.position.x - area.position.x
	var right := area.end.x - pet.end.x
	var above := pet.position.y - area.position.y
	var below := area.end.y - pet.end.y
	var pos := pet.get_center() - PANEL / 2
	if right >= PANEL.x + GAP or left >= PANEL.x + GAP:
		pos.x = pet.end.x + GAP if right >= PANEL.x + GAP else pet.position.x - PANEL.x - GAP
	elif maxi(above, below) >= PANEL.y + GAP:
		pos.y = pet.end.y + GAP if below >= above else pet.position.y - PANEL.y - GAP
	else:
		pos.x = area.end.x - PANEL.x if right >= left else area.position.x
	return Rect2i(pos.clamp(area.position, area.end - PANEL), PANEL)

func _box(color: Color, radius: int, border := Color.TRANSPARENT) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = color
	style.set_corner_radius_all(radius)
	if border.a > 0:
		style.set_border_width_all(1)
		style.border_color = border
	return style

func _place(control: Control, rect: Rect2i) -> void:
	body.add_child(control)
	control.position = rect.position
	control.size = rect.size

func _label(text: String, rect: Rect2i, font_size: int, color := INK) -> void:
	var label := Label.new()
	label.text = text
	label.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	label.add_theme_font_size_override("font_size", font_size)
	label.add_theme_color_override("font_color", color)
	_place(label, rect)

func _button(id: int, text: String, rect: Rect2i, color := Color.TRANSPARENT) -> Button:
	var b := Button.new()
	b.text = text
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.add_theme_stylebox_override("normal", _box(color, 9))
	b.add_theme_stylebox_override("hover", _box(Color("ffe4aa"), 9))
	b.add_theme_stylebox_override("pressed", _box(GOLD, 9))
	b.add_theme_stylebox_override("focus", _box(Color.TRANSPARENT, 9, Color("dd932d")))
	b.add_theme_font_size_override("font_size", 14)
	for key in ["font_color", "font_hover_color", "font_pressed_color", "font_focus_color"]:
		b.add_theme_color_override(key, INK)
	b.pressed.connect(func():
		hide()
		chosen.emit(id)
	)
	buttons[id] = b
	_place(b, rect)
	return b

func build(frames: SpriteFrames, actions: Array, scales: Array) -> void:
	transparent = true
	transparent_bg = true
	borderless = true
	unresizable = true
	var font := SystemFont.new()
	font.font_names = PackedStringArray(["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"])
	body.theme = Theme.new()
	body.theme.default_font = font
	add_child(body)
	body.position = Vector2(4, 3)
	body.size = Vector2(PANEL) - Vector2(8, 9)
	var bg := _box(PAPER, 17, Color("dfcdb2"))
	bg.shadow_size = 4
	bg.shadow_offset = Vector2(0, 1)
	bg.shadow_color = Color(0.22, 0.12, 0.03, 0.18)
	body.add_theme_stylebox_override("panel", bg)
	_label("咖喱狗", Rect2i(16, 8, 100, 30), 18)
	_button(32, "×", Rect2i(219, 9, 28, 28), PALE).add_theme_font_size_override("font_size", 19)
	var names := ["挥手", "跳跃", "歪头", "加油", "思考", "委屈"]
	var poses := [2, 2, 4, 1, 3, 3]
	for i in actions.size():
		var b := _button(i, names[i], Rect2i(14 + (i % 3) * 79, 45 + (i / 3) * 66, 74, 61), PALE)
		var thumbnail := frames.get_frame_texture(actions[i], poses[i]).get_image()
		thumbnail.resize(31, 34, Image.INTERPOLATE_LANCZOS)
		b.icon = ImageTexture.create_from_image(thumbnail)
		b.icon_alignment = HORIZONTAL_ALIGNMENT_CENTER
		b.vertical_icon_alignment = VERTICAL_ALIGNMENT_TOP
		b.expand_icon = true
		b.add_theme_constant_override("icon_max_width", 31)
		b.add_theme_constant_override("v_separation", 0)
		b.add_theme_font_size_override("font_size", 13)
		b.add_theme_stylebox_override("normal", _box(PALE, 10))
	for i in 2:
		var toggle := _button(10 + i, ["自由活动", "看向鼠标"][i], Rect2i(12 + i * 120, 179, 116, 32))
		toggle.alignment = HORIZONTAL_ALIGNMENT_LEFT
		var track := Panel.new()
		toggle.add_child(track)
		track.mouse_filter = Control.MOUSE_FILTER_IGNORE
		track.position = Vector2(73, 7)
		track.size = Vector2(33, 18)
		var knob := Panel.new()
		track.add_child(knob)
		knob.mouse_filter = Control.MOUSE_FILTER_IGNORE
		knob.size = Vector2(14, 14)
		knob.add_theme_stylebox_override("panel", _box(Color.WHITE, 7))
	_label("显示大小", Rect2i(16, 216, 130, 22), 13, MUTED)
	for i in scales.size():
		var percent: float = scales[i] * 100
		var caption := "%d%%" % percent if percent == floorf(percent) else "%.1f%%" % percent
		_button(20 + i, caption, Rect2i(14 + i * 59, 243, 55, 32), PALE)
	var line := ColorRect.new()
	line.color = Color("e8daca")
	_place(line, Rect2i(16, 287, 228, 1))
	_button(30, "回到主屏", Rect2i(12, 293, 94, 31))
	_button(31, "退出咖喱狗", Rect2i(145, 293, 103, 31)).add_theme_color_override("font_color", Color("a24c37"))

func show_beside(pet: Rect2i, area: Rect2i, roam: bool, follow: bool, zoom: int) -> void:
	for i in 2:
		var on: bool = [roam, follow][i]
		var track: Panel = buttons[10 + i].get_child(0)
		track.add_theme_stylebox_override("panel", _box(Color("d78b26") if on else Color("c8bfb3"), 9))
		track.get_child(0).position = Vector2(17 if on else 2, 2)
	for i in 4:
		buttons[20 + i].add_theme_stylebox_override("normal", _box(GOLD if i == zoom else PALE, 9))
	popup(placement(pet, area))
