import React, { Suspense, useEffect, useState } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { OrbitControls, PerspectiveCamera, Environment, Grid, useGLTF } from '@react-three/drei';
import * as THREE from 'three';
import './Viewer3D.css';

function Model({ url }) {
  const gltf = useGLTF(url, true); // true = suspend on load
  const meshRef = React.useRef();
  
  React.useEffect(() => {
    if (gltf && gltf.scene) {
      // First, rotate model 180 degrees around X-axis to fix vertical orientation
      // This fixes the issue where head is on the ground (upside down)
      gltf.scene.rotation.x = Math.PI;
      
      // Center and scale the model (after rotation)
      const box = new THREE.Box3().setFromObject(gltf.scene);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      
      // Center the model
      gltf.scene.position.x = -center.x;
      gltf.scene.position.y = -center.y;
      gltf.scene.position.z = -center.z;
      
      // Scale to reasonable size (max dimension ~2 units)
      const maxDim = Math.max(size.x, size.y, size.z);
      if (maxDim > 0) {
        const scale = 2 / maxDim;
        gltf.scene.scale.set(scale, scale, scale);
      }
    }
  }, [gltf]);
  
  if (!gltf || !gltf.scene) {
    return null;
  }
  
  return <primitive ref={meshRef} object={gltf.scene} />;
}

function Scene({ modelUrl }) {
  const controlsRef = React.useRef();
  const { camera } = useThree();
  
  // Set camera to side view when model loads
  React.useEffect(() => {
    if (modelUrl) {
      // Small delay to ensure model is loaded
      const timer = setTimeout(() => {
        // Set camera to side view (from the side, at eye level, zoomed out)
        // Position: x=7 (further back to see full body), y=1 (eye level), z=0 (centered)
        // This gives a side view matching the original image with full body visible
        camera.position.set(7, 1, 0);
        camera.lookAt(0, 1, 0);
        camera.updateProjectionMatrix();
        
        // Update controls to match
        if (controlsRef.current) {
          controlsRef.current.target.set(0, 1, 0);
          controlsRef.current.update();
        }
      }, 100);
      
      return () => clearTimeout(timer);
    }
  }, [modelUrl, camera]);
  
  return (
    <>
      <PerspectiveCamera makeDefault position={[7, 1, 0]} fov={60} />
      <OrbitControls 
        ref={controlsRef}
        enableDamping
        dampingFactor={0.05}
        minDistance={0.5}
        maxDistance={20}
        minPolarAngle={0}  // Allow looking from below
        maxPolarAngle={Math.PI}  // Allow full rotation
        enablePan={true}
        enableZoom={true}
        enableRotate={true}
        target={[0, 1, 0]}  // Look at center of human body (about 1m high)
      />
      
      {/* Lighting */}
      <ambientLight intensity={0.6} />
      <directionalLight position={[10, 10, 5]} intensity={1} castShadow />
      <directionalLight position={[-10, 10, -5]} intensity={0.5} />
      <pointLight position={[0, 3, 0]} intensity={0.5} />
      
      {/* Ground grid - positioned lower */}
      <Grid 
        args={[20, 20]} 
        cellSize={1} 
        cellThickness={0.5} 
        cellColor="#444"
        sectionSize={2}
        sectionThickness={1}
        sectionColor="#00ff88"
        fadeDistance={25}
        fadeStrength={1}
        position={[0, -0.5, 0]}  // Lower the grid
      />
      
      {/* 3D Model - centered and scaled */}
      {modelUrl && (
        <Suspense fallback={null}>
          <group position={[0, 0, 0]}>
            <Model url={modelUrl} />
          </group>
        </Suspense>
      )}
      
      {/* Environment */}
      <Environment preset="sunset" />
    </>
  );
}

function Viewer3D({ jobId, models, currentFrameIndex, onFrameChange }) {
  const [modelUrl, setModelUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [originalFrameUrl, setOriginalFrameUrl] = useState(null);

  useEffect(() => {
    if (models && models.length > 0) {
      // Ensure currentFrameIndex is within bounds
      const safeIndex = Math.max(0, Math.min(currentFrameIndex, models.length - 1));
      
      if (safeIndex !== currentFrameIndex && models.length > 0) {
        onFrameChange(safeIndex);
        return;
      }
      
      const model = models[safeIndex];
      if (model && model.url) {
        setLoading(true);
        setError('');
        setModelUrl(model.url);
        
        // Simulate loading delay
        setTimeout(() => setLoading(false), 300);
      } else {
        setError(`Model ${safeIndex + 1} not available`);
      }
    }
  }, [models, currentFrameIndex, onFrameChange]);

  // Update original frame URL when frame index changes
  useEffect(() => {
    if (jobId !== null && currentFrameIndex !== null) {
      setOriginalFrameUrl(`/api/frames/${jobId}/${currentFrameIndex}`);
    }
  }, [jobId, currentFrameIndex]);

  const handlePrevFrame = () => {
    if (currentFrameIndex > 0) {
      onFrameChange(currentFrameIndex - 1);
    }
  };

  const handleNextFrame = () => {
    if (currentFrameIndex < models.length - 1) {
      onFrameChange(currentFrameIndex + 1);
    }
  };

  const handleSliderChange = (e) => {
    const index = parseInt(e.target.value);
    onFrameChange(index);
  };

  return (
    <div className="viewer3d">
      {models.length === 0 ? (
        <div className="viewer-placeholder">
          <div className="placeholder-content">
            <div className="placeholder-icon">🎬</div>
            <p>No 3D models available</p>
          </div>
        </div>
      ) : (
        <>
          <div className="viewer-split">
            <div className="original-frame-container">
              <div className="frame-label">Original Frame</div>
              {originalFrameUrl ? (
                <img 
                  src={originalFrameUrl} 
                  alt={`Frame ${currentFrameIndex + 1}`}
                  className="original-frame"
                  onError={(e) => {
                    e.target.style.display = 'none';
                    const placeholder = e.target.parentElement.querySelector('.frame-placeholder');
                    if (placeholder) placeholder.style.display = 'flex';
                  }}
                />
              ) : null}
              <div className="frame-placeholder" style={{ display: originalFrameUrl ? 'none' : 'flex' }}>
                <div className="placeholder-icon">📷</div>
                <p>{originalFrameUrl ? 'Loading frame...' : 'No frame available'}</p>
              </div>
            </div>
            
            <div className="canvas-container">
              <div className="frame-label">3D Reconstruction</div>
              <Canvas
                shadows
                gl={{ antialias: true, alpha: true }}
                dpr={[1, 2]}
              >
                <Scene modelUrl={modelUrl} />
              </Canvas>
              
              {loading && (
                <div className="loading-overlay">
                  <div className="loading-spinner"></div>
                  <p>Loading 3D model...</p>
                </div>
              )}
              
              {error && (
                <div className="error-overlay">
                  <p>⚠️ {error}</p>
                </div>
              )}
            </div>
          </div>

          <div className="viewer-controls">
            <button 
              onClick={handlePrevFrame}
              disabled={currentFrameIndex === 0}
              className="control-button"
            >
              ⏮️ Prev
            </button>
            
            <div className="frame-slider">
              <input
                type="range"
                min="0"
                max={models.length - 1}
                value={currentFrameIndex}
                onChange={handleSliderChange}
                className="slider"
              />
              <div className="frame-info">
                Frame {currentFrameIndex + 1} / {models.length}
              </div>
            </div>
            
            <button 
              onClick={handleNextFrame}
              disabled={currentFrameIndex === models.length - 1}
              className="control-button"
            >
              Next ⏭️
            </button>
          </div>

          <div className="viewer-instructions">
            <p>🖱️ Left-click + drag to rotate | 🔄 Right-click + drag to pan | 🔍 Scroll to zoom</p>
          </div>
        </>
      )}
    </div>
  );
}

export default Viewer3D;

