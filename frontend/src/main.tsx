import React from "react";
import { createRoot } from "react-dom/client";
import App from "@emo/app";
import { desktopServices } from "./desktop";
import "./styles/globals.css";

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App desktop={desktopServices()} />
  </React.StrictMode>
);
