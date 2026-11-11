import type { DesktopServices } from "@emo/app";
export function desktopServices(): DesktopServices | undefined {
  const internals = (window as unknown as { __TAURI_INTERNALS__?: DesktopServices }).__TAURI_INTERNALS__;
  return internals ? { invoke: (command, args) => internals.invoke(command, args) } : undefined;
}
