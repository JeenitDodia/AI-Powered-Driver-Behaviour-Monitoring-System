import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api, wsUrl } from "../services/api";

const AppContext = createContext(null);

export function AppProvider({ children }) {
  const [systemStatus, setSystemStatus] = useState(null);
  const [modelsStatus, setModelsStatus] = useState(null);
  const [settings, setSettings] = useState(null);
  const [drivers, setDrivers] = useState([]);
  const [selectedDriverId, setSelectedDriverId] = useState("");
  const [telemetry, setTelemetry] = useState(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [theme, setTheme] = useState("dark");

  const wsRef = useRef(null);
  const reconnectTimer = useRef(null);

  const refreshCore = useCallback(async () => {
    try {
      const [sys, mods, cfg, drvList] = await Promise.all([
        api.getSystemStatus(),
        api.getModelsStatus(),
        api.getSettings(),
        api.getDrivers(),
      ]);
      setSystemStatus(sys);
      setModelsStatus(mods);
      setSettings(cfg);
      setDrivers(drvList);
      if (cfg?.ui?.theme) {
        setTheme(cfg.ui.theme);
      }
    } catch (err) {
      console.error("Failed refreshing core system state:", err);
    }
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    refreshCore();
  }, [refreshCore]);

  useEffect(() => {
    let cancelled = false;

    function connectWs() {
      if (cancelled) return;
      const socket = new WebSocket(wsUrl("/ws/monitoring"));
      wsRef.current = socket;

      socket.onopen = () => {
        if (!cancelled) setWsConnected(true);
      };

      socket.onmessage = (evt) => {
        try {
          const payload = JSON.parse(evt.data);
          setTelemetry(payload);
        } catch (err) {
          console.error("Invalid telemetry JSON:", err);
        }
      };

      socket.onclose = () => {
        if (cancelled) return;
        setWsConnected(false);
        reconnectTimer.current = setTimeout(connectWs, 2500);
      };

      socket.onerror = () => {
        socket.close();
      };
    }

    connectWs();
    return () => {
      cancelled = true;
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  return (
    <AppContext.Provider
      value={{
        systemStatus,
        modelsStatus,
        settings,
        setSettings,
        drivers,
        setDrivers,
        selectedDriverId,
        setSelectedDriverId,
        telemetry,
        wsConnected,
        theme,
        setTheme,
        refreshCore,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useApp() {
  return useContext(AppContext);
}
