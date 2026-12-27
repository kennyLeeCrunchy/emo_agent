import React from "react";
import { createRoot } from "react-dom/client";
import App from "@emo/app";
import { desktopServices } from "./desktop";
import "./styles/globals.css";

import { connectLocal } from "@emo/api-client/api";

const root = createRoot(document.getElementById("root")!);
const token = new URLSearchParams(location.hash.slice(1)).get("emo-token");
if (token) history.replaceState(null, "", location.pathname + location.search);
const credential = token || sessionStorage.getItem("emo-access") || "";
connectLocal(credential).then(userId => {
  if (credential) sessionStorage.setItem("emo-access", credential);
  root.render(<React.StrictMode><App desktop={desktopServices()} userId={userId} /></React.StrictMode>);
}).catch(() => {
  sessionStorage.removeItem("emo-access");
  root.render(<main role="alert">请打开后端启动时提供的本机链接，或重新启动桌面客户端。</main>);
});
