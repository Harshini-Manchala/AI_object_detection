import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import './App.css';

const API_BASE = 'http://localhost:5000';

function App() {
  const [isActive, setIsActive] = useState(false);
  const [stats, setStats] = useState({
    object_count: 0,
    tracked_objects: [],
    alerts: [],
    line_crossings: 0,
    fps: 0
  });
  const [error, setError] = useState(null);
  const videoRef = useRef(null);
  const statsIntervalRef = useRef(null);

  const startCamera = useCallback(async () => {
    try {
      setError(null);
      await axios.post(`${API_BASE}/start`);
      setIsActive(true);
    } catch (err) {
      setError('Failed to start camera. Make sure backend is running.');
      console.error(err);
    }
  }, []);

  const stopCamera = useCallback(async () => {
    try {
      await axios.post(`${API_BASE}/stop`);
      setIsActive(false);
    } catch (err) {
      console.error('Failed to stop camera:', err);
    }
  }, []);

  const fetchStats = useCallback(async () => {
    try {
      const response = await axios.get(`${API_BASE}/stats`);
      setStats(response.data);
    } catch (err) {
      console.error('Failed to fetch stats:', err);
    }
  }, []);

  useEffect(() => {
    if (isActive) {
      fetchStats();
      statsIntervalRef.current = setInterval(fetchStats, 200);
    } else {
      if (statsIntervalRef.current) {
        clearInterval(statsIntervalRef.current);
      }
    }

    return () => {
      if (statsIntervalRef.current) {
        clearInterval(statsIntervalRef.current);
      }
    };
  }, [isActive, fetchStats]);

  const getActionColor = (action) => {
    switch (action) {
      case 'running': return '#ff9800';
      case 'walking': return '#4caf50';
      case 'sitting': return '#2196f3';
      case 'standing': return '#9e9e9e';
      default: return '#757575';
    }
  };

  const formatAlert = (alert) => {
    if (!alert) return null;
    return alert.split('_').map(w => w.charAt(0) + w.slice(1).toLowerCase()).join(' ');
  };

  return (
    <div className="app">
      <header className="app-header">
        <h1>AI Smart Surveillance System</h1>
        <div className="status-indicator">
          <span className={`status-dot ${isActive ? 'active' : 'inactive'}`}></span>
          <span>{isActive ? 'System Active' : 'System Standby'}</span>
        </div>
      </header>

      <div className="main-content">
        <div className="video-section">
          <div className="video-container">
            {isActive ? (
              <img
                ref={videoRef}
                src={`${API_BASE}/video`}
                alt="Live Surveillance Feed"
                className="video-feed"
              />
            ) : (
              <div className="video-placeholder">
                <div className="placeholder-icon">📹</div>
                <p>Camera is off</p>
                <p className="placeholder-hint">Click "Start Camera" to begin surveillance</p>
              </div>
            )}
          </div>

          <div className="controls">
            {!isActive ? (
              <button className="btn btn-start" onClick={startCamera}>
                <span className="btn-icon">▶</span>
                Start Camera
              </button>
            ) : (
              <button className="btn btn-stop" onClick={stopCamera}>
                <span className="btn-icon">■</span>
                Stop Camera
              </button>
            )}
          </div>

          {error && (
            <div className="error-message">
              {error}
            </div>
          )}
        </div>

        <div className="sidebar">
          <div className="stats-panel">
            <h2>System Statistics</h2>
            <div className="stat-item">
              <span className="stat-label">FPS</span>
              <span className="stat-value">{stats.fps}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Objects Tracked</span>
              <span className="stat-value">{stats.object_count}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Line Crossings</span>
              <span className="stat-value">{stats.line_crossings}</span>
            </div>
          </div>

          <div className="objects-panel">
            <h2>Tracked Objects</h2>
            <div className="objects-list">
              {stats.tracked_objects.length === 0 ? (
                <p className="no-objects">No objects detected</p>
              ) : (
                stats.tracked_objects.map((obj) => (
                  <div key={obj.id} className={`object-card ${obj.alert ? 'alert' : ''}`}>
                    <div className="object-header">
                      <span className="object-id">ID: {obj.id}</span>
                      <span 
                        className="object-class"
                        style={{ backgroundColor: getActionColor(obj.action) }}
                      >
                        {obj.action}
                      </span>
                    </div>
                    <div className="object-details">
                      <div className="detail-row">
                        <span>Class:</span>
                        <span>{obj.class}</span>
                      </div>
                      <div className="detail-row">
                        <span>Speed:</span>
                        <span>{obj.speed.toFixed(1)} km/h</span>
                      </div>
                      <div className="detail-row">
                        <span>Position:</span>
                        <span>[{Math.round(obj.position[0])}, {Math.round(obj.position[1])}]</span>
                      </div>
                    </div>
                    {obj.alert && (
                      <div className="alert-badge">
                        ⚠ {formatAlert(obj.alert)}
                      </div>
                    )}
                    {obj.trajectory && obj.trajectory.length > 1 && (
                      <div className="trajectory-info">
                        Trajectory: {obj.trajectory.length} points
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>

          {stats.alerts && stats.alerts.length > 0 && (
            <div className="alerts-panel">
              <h2>Active Alerts</h2>
              {stats.alerts.map((alert, index) => (
                <div key={index} className="alert-item">
                  ⚠️ {formatAlert(alert)}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <footer className="app-footer">
        <p>AI-Based Smart Surveillance System with Action Recognition</p>
        <p className="tech-stack">
          YOLOv8 • DeepSORT • Flask • React
        </p>
      </footer>
    </div>
  );
}

export default App;
