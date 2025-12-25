import React, { useState } from 'react';
import './App.css';
import UploadSection from './components/UploadSection';
import Viewer3D from './components/Viewer3D';
import AnalysisPanel from './components/AnalysisPanel';

function App() {
  const [currentJob, setCurrentJob] = useState(null);
  const [analysisResults, setAnalysisResults] = useState(null);
  const [models, setModels] = useState([]);
  const [currentFrameIndex, setCurrentFrameIndex] = useState(0);

  const handleAnalysisComplete = (jobId, results) => {
    setCurrentJob(jobId);
    setAnalysisResults(results);
    
    // Fetch models list
    fetch(`/api/models/${jobId}`)
      .then(res => res.json())
      .then(data => {
        if (data.models) {
          setModels(data.models);
          setCurrentFrameIndex(0);
        }
      })
      .catch(err => console.error('Failed to fetch models:', err));
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🎾 Tennis Swing 3D Analyzer</h1>
        <p>Analyze tennis swings with AI-powered 3D reconstruction</p>
      </header>
      
      <div className="App-container">
        {!currentJob ? (
          <UploadSection onAnalysisComplete={handleAnalysisComplete} />
        ) : (
          <div className="analysis-view">
            <div className="viewer-container">
              <Viewer3D 
                jobId={currentJob}
                models={models}
                currentFrameIndex={currentFrameIndex}
                onFrameChange={setCurrentFrameIndex}
              />
            </div>
            
            <div className="panel-container">
              <AnalysisPanel 
                results={analysisResults}
                models={models}
                currentFrameIndex={currentFrameIndex}
                onFrameChange={setCurrentFrameIndex}
                onReset={() => {
                  setCurrentJob(null);
                  setAnalysisResults(null);
                  setModels([]);
                  setCurrentFrameIndex(0);
                }}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;


