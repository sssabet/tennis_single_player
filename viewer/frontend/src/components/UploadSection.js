import React, { useState } from 'react';
import axios from 'axios';
import './UploadSection.css';

function UploadSection({ onAnalysisComplete }) {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [side, setSide] = useState('right');

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setError('');
      setStatus('');
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a video file');
      return;
    }

    setUploading(true);
    setError('');
    setStatus('Uploading video...');
    setProgress(10);

    const formData = new FormData();
    formData.append('file', file);

    try {
      // Upload video
      const uploadRes = await axios.post('/api/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      const jobId = uploadRes.data.job_id;
      setStatus('Video uploaded. Starting analysis...');
      setProgress(30);
      setUploading(false);
      setAnalyzing(true);

      // Start analysis
      await axios.post(`/api/analyze/${jobId}`, null, {
        params: { side }
      });

      setStatus('Analyzing swing...');
      setProgress(50);

      // Poll for status
      const checkStatus = async () => {
        try {
          const statusRes = await axios.get(`/api/status/${jobId}`);
          const { status: jobStatus, progress: jobProgress, error: jobError } = statusRes.data;

          if (jobProgress) {
            setProgress(jobProgress);
          }

          if (jobStatus === 'completed') {
            setStatus('Analysis complete! Loading results...');
            setProgress(90);

            // Fetch results
            const resultsRes = await axios.get(`/api/results/${jobId}`);
            setProgress(100);
            setStatus('Done!');
            
            setTimeout(() => {
              onAnalysisComplete(jobId, resultsRes.data.results);
            }, 500);

          } else if (jobStatus === 'error') {
            setError(jobError || 'Analysis failed');
            setAnalyzing(false);
          } else if (jobStatus === 'processing') {
            setStatus('Processing video frames...');
            setTimeout(checkStatus, 2000); // Check again in 2 seconds
          } else {
            setTimeout(checkStatus, 1000);
          }
        } catch (err) {
          console.error('Status check error:', err);
          setTimeout(checkStatus, 2000);
        }
      };

      checkStatus();

    } catch (err) {
      setError(err.response?.data?.detail || 'Upload failed');
      setUploading(false);
      setAnalyzing(false);
      setProgress(0);
    }
  };

  return (
    <div className="upload-section">
      <div className="upload-card">
        <div className="upload-icon">📹</div>
        
        <h2>Upload Tennis Swing Video</h2>
        <p className="upload-description">
          Upload a side-view video of a tennis swing for 3D analysis
        </p>

        <div className="upload-area">
          <input
            type="file"
            id="file-input"
            accept="video/*"
            onChange={handleFileChange}
            disabled={uploading || analyzing}
            className="file-input"
          />
          <label htmlFor="file-input" className="file-label">
            <span className="file-icon">📁</span>
            <span className="file-text">
              {file ? file.name : 'Choose video file'}
            </span>
          </label>
        </div>

        <div className="options">
          <label className="option-label">
            Track arm:
            <select 
              value={side} 
              onChange={(e) => setSide(e.target.value)}
              disabled={uploading || analyzing}
              className="option-select"
            >
              <option value="right">Right</option>
              <option value="left">Left</option>
            </select>
          </label>
        </div>

        {(uploading || analyzing) && (
          <div className="progress-container">
            <div className="progress-bar">
              <div 
                className="progress-fill" 
                style={{ width: `${progress}%` }}
              />
            </div>
            <p className="progress-text">{status} ({progress}%)</p>
          </div>
        )}

        {error && (
          <div className="error-message">
            ⚠️ {error}
          </div>
        )}

        <button
          onClick={handleUpload}
          disabled={!file || uploading || analyzing}
          className="upload-button"
        >
          {uploading || analyzing ? 'Processing...' : 'Analyze Swing'}
        </button>

        <div className="upload-info">
          <p>Supported formats: MP4, AVI, MOV</p>
          <p>Max size: 500 MB</p>
          <p>Best results: Side view, clear visibility, 30+ FPS</p>
        </div>
      </div>
    </div>
  );
}

export default UploadSection;


