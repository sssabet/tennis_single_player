import React from 'react';
import './AnalysisPanel.css';

function AnalysisPanel({ results, models, currentFrameIndex, onFrameChange, onReset }) {
  if (!results) {
    return (
      <div className="analysis-panel">
        <div className="panel-placeholder">
          <p>No analysis results available</p>
        </div>
      </div>
    );
  }

  const swingAnalysis = results.swing_analysis || {};
  const videoInfo = results.video_info || {};

  return (
    <div className="analysis-panel">
      <div className="panel-section">
        <h3>🎥 Video Info</h3>
        <div className="info-grid">
          <div className="info-item">
            <span className="info-label">FPS:</span>
            <span className="info-value">{videoInfo.fps?.toFixed(2)}</span>
          </div>
          <div className="info-item">
            <span className="info-label">Resolution:</span>
            <span className="info-value">{videoInfo.width}x{videoInfo.height}</span>
          </div>
          <div className="info-item">
            <span className="info-label">Duration:</span>
            <span className="info-value">{videoInfo.duration?.toFixed(2)}s</span>
          </div>
          <div className="info-item">
            <span className="info-label">Total Frames:</span>
            <span className="info-value">{videoInfo.total_frames}</span>
          </div>
        </div>
      </div>

      <div className="panel-section">
        <h3>🎬 Frame Navigation ({models.length} frames)</h3>
        <div className="frame-grid" style={{ maxHeight: '400px', overflowY: 'auto' }}>
          {models.map((model, idx) => (
            <div
              key={idx}
              className={`frame-thumb ${idx === currentFrameIndex ? 'active' : ''}`}
              onClick={() => onFrameChange(idx)}
              title={`Frame ${idx + 1}`}
            >
              <div className="thumb-number">{idx + 1}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="panel-section">
        <h3>📁 Outputs</h3>
        <div className="output-list">
          <div className="output-item">
            <span>3D Models</span>
            <span className="output-count">{models.length}</span>
          </div>
          <div className="output-item">
            <span>Swing Frames</span>
            <span className="output-count">{swingAnalysis.end_frame - swingAnalysis.start_frame + 1}</span>
          </div>
        </div>
      </div>

      <div className="panel-actions">
        <button onClick={onReset} className="reset-button">
          🔄 Analyze New Video
        </button>
      </div>
    </div>
  );
}

export default AnalysisPanel;


