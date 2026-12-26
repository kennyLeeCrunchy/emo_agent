# 咖喱狗 · Windows 桌宠

使用 Godot 4.5.1 标准版、GDScript 与兼容渲染器。单文件 Windows x64 原型，双击 `../.release/Galgyo.exe`。仅加载本地素材，不启动其他服务。

## 日常交互

- 单击打气，连续点击可跳跃。左右拖动播放对应跑步。松开停在当前位置。
- 右键点播挥手、跳跃、歪头、加油、委屈或思考，可切换漫游、看向鼠标及 50%、62.5%、75%、100% 四档大小。首次启动默认 50%。
- 菜单优先在右侧打开，空间不足时改到左侧或上下。待机时在 320 像素范围内按眼睛位置判断鼠标方向，鼠标停止后约 0.7 秒恢复原姿势。
- 托盘左键找回，右键菜单可退出。配置保存在 `user://desktop.cfg`。
- 74 个非空格分布在 11 行，每格 192 × 208。朝向行选用正面和侧面并镜像。透明区按各帧轮廓凸包加少量边距穿透，耳朵间等凹处也可能接收点击。

## 从源码构建

用 Godot 打开 project.godot。个人使用的图集和图标不纳入 Git。需要从本机 Winter/Desktop-Pet-github-sync 下的 desktop-pet-galgyo/assets 复制 spritesheet.png、galgyo.ico，以及 docs/galgyo-preview.png 到本目录 assets。

安装匹配的 Windows 导出模板后，在本目录运行以下命令。输出目录需预先存在。当前本地构建额外在导出前通过 PyInstaller 的 CopyIcons 给模板副本写入 galgyo.ico，直接使用官方模板也可运行，但文件图标不同。

```powershell
godot --headless --import
godot --headless -- --verify
godot --headless --export-release "Windows Desktop" ../.release/Galgyo.exe
```

给 EXE 添加 `-- --verify` 可自动测试动画、模拟拖动、缩放、漫游、跳跃回待机、透明像素与菜单。图形测试在 EXE 旁输出 pet-check.png 和 pet-menu.png 并自动退出。

## 来源

沿用个人非商业同人项目 Galgyo 的图集与原始帧间隔参考，角色权利归相关权利人。Pati 的 MIT 许可和来源见 [NOTICE.txt](NOTICE.txt)。保留其按行切分 AtlasTexture 的实现，鼠标穿透改为每帧缓存轮廓。未引入 Pati 的 AI、存档、自动更新或角色资产。
