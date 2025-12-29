import React, { useState } from 'react';
import './App.css';
import UploadSection from './components/UploadSection';
import Viewer3D from './components/Viewer3D';
import AnalysisPanel from './components/AnalysisPanel';

function App() {
  const [currentJob, setCurrentJob] = useState(null);
  const [analysisResults, setAnalysisResults] = useState(null);
  const [models, setModels] = useState([]);
  const [frames, setFrames] = useState(null);
  const [multiPerson, setMultiPerson] = useState(false);
  const [currentFrameIndex, setCurrentFrameIndex] = useState(0);
  const [videoWidth, setVideoWidth] = useState(1920);
  const [videoHeight, setVideoHeight] = useState(1080);

  const handleAnalysisComplete = (jobId, results) => {
    setCurrentJob(jobId);
    setAnalysisResults(results);
    
    // Fetch models list
    fetch(`/api/models/${jobId}`)
      .then(res => res.json())
      .then(data => {
        console.log('API response:', data);  // Debug logging
        
        if (data.multi_person) {
          // Multi-person mode
          console.log('Multi-person mode detected, frames:', data.frames?.length);
          setMultiPerson(true);
          setFrames(data.frames || []);
          setModels([]);
        } else {
          // Single-person mode
          console.log('Single-person mode detected, models:', data.models?.length);
          setMultiPerson(false);
          setModels(data.models || []);
          setFrames(null);
        }
        
        // Set video dimensions from API response
        if (data.video_width && data.video_height) {
          console.log(`Video dimensions: ${data.video_width}x${data.video_height}`);
          setVideoWidth(data.video_width);
          setVideoHeight(data.video_height);
        } else {
          console.warn('Video dimensions not provided, using default 1920x1080');
        }
        
        setCurrentFrameIndex(0);
      })
      .catch(err => {
        console.error('Failed to fetch models:', err);
        console.error('Error details:', err.message);
      });
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>Tennis Swing 3D Reconstruction</h1>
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
                frames={frames}
                multiPerson={multiPerson}
                currentFrameIndex={currentFrameIndex}
                onFrameChange={setCurrentFrameIndex}
                videoWidth={videoWidth}
                videoHeight={videoHeight}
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
                  setFrames(null);
                  setMultiPerson(false);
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


