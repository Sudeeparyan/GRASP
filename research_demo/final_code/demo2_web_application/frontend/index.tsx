import React from "react";
import ReactDOM from "react-dom/client";
// Emergency Demo Mode - Uses scripted JSON scenarios (no AI API calls)
import EmergencyApp from "./EmergencyApp";
// Original App with AI API calls (disabled for emergency mode)
// import App from './App';

const rootElement = document.getElementById("root");
if (!rootElement) {
  throw new Error("Could not find root element to mount to");
}

const root = ReactDOM.createRoot(rootElement);
root.render(
  <React.StrictMode>
    <EmergencyApp />
  </React.StrictMode>
);
