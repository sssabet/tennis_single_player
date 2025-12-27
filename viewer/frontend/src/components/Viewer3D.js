import React, { Suspense, useEffect, useState, useMemo } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { OrbitControls, PerspectiveCamera, Environment, Grid, useGLTF } from '@react-three/drei';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader';
import * as THREE from 'three';
import './Viewer3D.css';

// Preload GLTF models for smooth playback
const preloadGLTF = (url) => {
  const loader = new GLTFLoader();
  return new Promise((resolve, reject) => {
    loader.load(url, resolve, undefined, reject);
  });
};

// Shared reference for consistent positioning - stored at module level
// This ensures all models use the same reference point
const positioningRef = {
  center: null,
  scale: null,
  isSet: false,
  reset: function() {
    this.center = null;
    this.scale = null;
    this.isSet = false;
  }
};

function Model({ url, opacity = 1.0, isFirstFrame = false, onReferenceSet = null }) {
  const gltf = useGLTF(url, true); // true = suspend on load
  const meshRef = React.useRef();
  const groupRef = React.useRef();
  
  React.useEffect(() => {
    if (gltf && gltf.scene) {
      // First, rotate model 180 degrees around X-axis to fix vertical orientation
      // This fixes the issue where head is on the ground (upside down)
      gltf.scene.rotation.x = Math.PI;
      
      // Calculate bounding box (after rotation)
      const box = new THREE.Box3().setFromObject(gltf.scene);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      
      // Set reference from first frame to ensure consistent positioning
      if (isFirstFrame && !positioningRef.isSet) {
        positioningRef.center = center.clone();
        const maxDim = Math.max(size.x, size.y, size.z);
        positioningRef.scale = maxDim > 0 ? 2 / maxDim : 1.0;
        positioningRef.isSet = true;
        if (onReferenceSet) {
          onReferenceSet(positioningRef.center, positioningRef.scale);
        }
      }
      
      // Use reference center and scale for consistent positioning across all frames
      // This prevents the model from jumping between frames
      if (positioningRef.isSet) {
        gltf.scene.position.x = -positioningRef.center.x;
        gltf.scene.position.y = -positioningRef.center.y;
        gltf.scene.position.z = -positioningRef.center.z;
        gltf.scene.scale.set(positioningRef.scale, positioningRef.scale, positioningRef.scale);
      } else {
        // Fallback: center this model if reference not set yet
        gltf.scene.position.x = -center.x;
        gltf.scene.position.y = -center.y;
        gltf.scene.position.z = -center.z;
        const maxDim = Math.max(size.x, size.y, size.z);
        const scale = maxDim > 0 ? 2 / maxDim : 1.0;
        gltf.scene.scale.set(scale, scale, scale);
      }
    }
  }, [gltf, isFirstFrame, onReferenceSet]);
  
  // Animate opacity for smooth transitions
  React.useEffect(() => {
    if (groupRef.current) {
      groupRef.current.traverse((child) => {
        if (child.isMesh) {
          if (!child.material) return;
          const materials = Array.isArray(child.material) ? child.material : [child.material];
          materials.forEach((mat) => {
            mat.transparent = opacity < 1.0;
            mat.opacity = opacity;
          });
        }
      });
    }
  }, [opacity]);
  
  if (!gltf || !gltf.scene) {
    return null;
  }
  
  return (
    <group ref={groupRef}>
      <primitive ref={meshRef} object={gltf.scene} />
    </group>
  );
}

function Scene({ modelUrl, modelUrls = [], allModelUrls = [], currentFrameIndex = 0, isPlaying = false, jobId = null }) {
  const controlsRef = React.useRef();
  const { camera } = useThree();
  const currentJobIdRef = React.useRef(jobId);
  
  const hasModels = modelUrl || modelUrls.length > 0 || allModelUrls.length > 0;
  
  // Reset positioning reference when job changes
  React.useEffect(() => {
    if (jobId !== currentJobIdRef.current) {
      positioningRef.reset();
      currentJobIdRef.current = jobId;
    }
  }, [jobId]);
  
  // Set camera to side view when model loads
  React.useEffect(() => {
    if (hasModels) {
      // Small delay to ensure model is loaded
      const timer = setTimeout(() => {
        // Set camera to side view (from the side, at eye level, zoomed out)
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
  }, [hasModels, camera]);
  
  // Calculate opacity for smooth transitions
  const getModelOpacity = (index) => {
    if (allModelUrls.length === 0) return 1.0;
    const distance = Math.abs(index - currentFrameIndex);
    if (distance === 0) return 1.0;
    // During playback, show current frame fully, hide others for smooth video effect
    // When not playing, only show current frame
    return 0.0; // Hide other frames for clean video playback
  };
  
  return (
    <>
      <PerspectiveCamera makeDefault position={[7, 1, 0]} fov={60} />
      <OrbitControls 
        ref={controlsRef}
        enableDamping
        dampingFactor={0.05}
        minDistance={0.5}
        maxDistance={20}
        minPolarAngle={0}
        maxPolarAngle={Math.PI}
        enablePan={true}
        enableZoom={true}
        enableRotate={true}
        target={[0, 1, 0]}
      />
      
      {/* Lighting */}
      <ambientLight intensity={0.6} />
      <directionalLight position={[10, 10, 5]} intensity={1} castShadow />
      <directionalLight position={[-10, 10, -5]} intensity={0.5} />
      <pointLight position={[0, 3, 0]} intensity={0.5} />
      
      {/* Ground grid */}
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
        position={[0, -0.5, 0]}
      />
      
      {/* Pre-loaded models for smooth video playback - only render current and next frame */}
      {allModelUrls.length > 0 && (() => {
        const framesToRender = [];
        // Always render current frame
        if (currentFrameIndex < allModelUrls.length && allModelUrls[currentFrameIndex]) {
          framesToRender.push({ 
            index: currentFrameIndex, 
            url: allModelUrls[currentFrameIndex], 
            opacity: 1.0,
            isFirstFrame: currentFrameIndex === 0
          });
        }
        // During playback, pre-render next frame for smoother transition
        if (isPlaying && currentFrameIndex + 1 < allModelUrls.length && allModelUrls[currentFrameIndex + 1]) {
          framesToRender.push({ 
            index: currentFrameIndex + 1, 
            url: allModelUrls[currentFrameIndex + 1], 
            opacity: 0.0,
            isFirstFrame: false
          });
        }
        
        return framesToRender.map(({ index, url, opacity, isFirstFrame }) => (
          <Suspense key={`preload-${url}-${index}`} fallback={null}>
            <group position={[0, 0, 0]}>
              <Model url={url} opacity={opacity} isFirstFrame={isFirstFrame} />
            </group>
          </Suspense>
        ));
      })()}
      
      {/* Single model (fallback for non-video mode) */}
      {modelUrl && allModelUrls.length === 0 && (
        <Suspense fallback={null}>
          <group position={[0, 0, 0]}>
            <Model url={modelUrl} isFirstFrame={true} />
          </group>
        </Suspense>
      )}
      
      {/* Multiple models (multi-person) */}
      {modelUrls.length > 0 && allModelUrls.length === 0 && modelUrls.map((url, idx) => (
        <Suspense key={`${url}-${idx}`} fallback={null}>
          <group position={[idx * 2.5 - (modelUrls.length - 1) * 1.25, 0, 0]}>
            <Model url={url} isFirstFrame={idx === 0} />
          </group>
        </Suspense>
      ))}
      
      {/* Environment */}
      <Environment preset="sunset" />
    </>
  );
}

function Viewer3D({ jobId, models, currentFrameIndex, onFrameChange, multiPerson = false, frames = null }) {
  const [modelUrl, setModelUrl] = useState(null);
  const [modelUrls, setModelUrls] = useState([]); // For multi-person
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [originalFrameUrl, setOriginalFrameUrl] = useState(null);
  const [selectedPerson, setSelectedPerson] = useState(null); // null = show all
  const [availablePersons, setAvailablePersons] = useState([]);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1.0); // frames per second multiplier
  const [loop, setLoop] = useState(true);
  const [allModelUrls, setAllModelUrls] = useState([]); // All model URLs for pre-loading
  const [preloadProgress, setPreloadProgress] = useState(0);
  const [isPreloading, setIsPreloading] = useState(false);

  useEffect(() => {
    // If we have pre-loaded models, skip the loading logic (models are already cached)
    if (allModelUrls.length > 0) {
      // Just update person info for multi-person mode
      if (multiPerson && frames && frames.length > 0) {
        const safeIndex = Math.max(0, Math.min(currentFrameIndex, frames.length - 1));
        const frame = frames[safeIndex];
        if (frame && frame.persons && frame.persons.length > 0) {
          const personIds = frame.persons.map(p => p.person_id);
          setAvailablePersons(personIds);
        }
      }
      return; // Skip loading, use pre-loaded models
    }
    
    // Fallback to original loading behavior if pre-loading hasn't completed
    if (multiPerson && frames && frames.length > 0) {
      // Multi-person mode: handle frames data
      const safeIndex = Math.max(0, Math.min(currentFrameIndex, frames.length - 1));
      
      if (safeIndex !== currentFrameIndex && frames.length > 0) {
        onFrameChange(safeIndex);
        return;
      }
      
      const frame = frames[safeIndex];
      if (frame && frame.persons && frame.persons.length > 0) {
        setLoading(true);
        setError('');
        
        // Extract person IDs
        const personIds = frame.persons.map(p => p.person_id);
        setAvailablePersons(personIds);
        
        // If showing specific person
        if (selectedPerson !== null) {
          const person = frame.persons.find(p => p.person_id === selectedPerson);
          if (person && person.url) {
            setModelUrl(person.url);
            setModelUrls([]);
          } else {
            setError(`Person ${selectedPerson} not found in this frame`);
          }
        } else {
          // Show all persons
          const urls = frame.persons.map(p => p.url);
          setModelUrls(urls);
          setModelUrl(null);
        }
        
        setTimeout(() => setLoading(false), 300);
      } else {
        setError(`Frame ${safeIndex + 1} has no persons`);
      }
    } else if (models && models.length > 0) {
      // Single-person mode: original behavior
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
        setModelUrls([]);
        
        setTimeout(() => setLoading(false), 300);
      } else {
        setError(`Model ${safeIndex + 1} not available`);
      }
    }
  }, [models, frames, currentFrameIndex, onFrameChange, multiPerson, selectedPerson, allModelUrls]);

  // Update original frame URL when frame index changes
  useEffect(() => {
    if (jobId !== null && currentFrameIndex !== null) {
      setOriginalFrameUrl(`/api/frames/${jobId}/${currentFrameIndex}`);
    }
  }, [jobId, currentFrameIndex]);

  // Calculate total frames
  const totalFrames = multiPerson ? (frames ? frames.length : 0) : (models ? models.length : 0);

  // Collect all model URLs for pre-loading
  const collectAllModelUrls = useMemo(() => {
    const urls = [];
    if (multiPerson && frames) {
      frames.forEach((frame) => {
        if (frame && frame.persons) {
          if (selectedPerson !== null) {
            const person = frame.persons.find(p => p.person_id === selectedPerson);
            if (person && person.url) {
              urls.push(person.url);
            }
          } else {
            frame.persons.forEach((person) => {
              if (person.url) urls.push(person.url);
            });
          }
        }
      });
    } else if (models) {
      models.forEach((model) => {
        if (model && model.url) {
          urls.push(model.url);
        }
      });
    }
    return urls;
  }, [models, frames, multiPerson, selectedPerson]);

  // Pre-load all models when component loads or when starting playback
  useEffect(() => {
    if (collectAllModelUrls.length === 0) {
      setAllModelUrls([]);
      return;
    }

    // Pre-load models for smooth video playback
    setIsPreloading(true);
    setPreloadProgress(0);
    setAllModelUrls(collectAllModelUrls);

    // Pre-load models using GLTFLoader
    let loaded = 0;
    const loadPromises = collectAllModelUrls.map((url) => {
      return preloadGLTF(url)
        .then(() => {
          loaded++;
          setPreloadProgress((loaded / collectAllModelUrls.length) * 100);
        })
        .catch((err) => {
          console.warn(`Failed to preload ${url}:`, err);
          loaded++;
          setPreloadProgress((loaded / collectAllModelUrls.length) * 100);
        });
    });

    Promise.all(loadPromises).then(() => {
      setIsPreloading(false);
      setPreloadProgress(100);
    });
  }, [collectAllModelUrls]);

  const handlePrevFrame = () => {
    if (currentFrameIndex > 0) {
      onFrameChange(currentFrameIndex - 1);
    }
  };

  const handleNextFrame = () => {
    if (currentFrameIndex < totalFrames - 1) {
      onFrameChange(currentFrameIndex + 1);
    }
  };

  const handleSliderChange = (e) => {
    const index = parseInt(e.target.value);
    onFrameChange(index);
  };

  const handlePersonChange = (e) => {
    const value = e.target.value;
    setSelectedPerson(value === 'all' ? null : parseInt(value));
  };

  // Auto-playback effect
  useEffect(() => {
    if (!isPlaying || totalFrames === 0) {
      return;
    }

    // Calculate interval based on playback speed (target ~30fps base)
    const baseFps = 30;
    const intervalMs = (1000 / baseFps) / playbackSpeed;

    const intervalId = setInterval(() => {
      if (currentFrameIndex < totalFrames - 1) {
        onFrameChange(currentFrameIndex + 1);
      } else {
        // Reached end
        if (loop) {
          // Loop back to start
          onFrameChange(0);
        } else {
          // Stop playback
          setIsPlaying(false);
        }
      }
    }, intervalMs);

    return () => clearInterval(intervalId);
  }, [isPlaying, currentFrameIndex, totalFrames, playbackSpeed, loop, onFrameChange]);

  const handlePlayPause = () => {
    setIsPlaying(!isPlaying);
  };

  const handleStop = () => {
    setIsPlaying(false);
    onFrameChange(0); // Reset to first frame
  };

  const handleSpeedChange = (e) => {
    const speed = parseFloat(e.target.value);
    setPlaybackSpeed(speed);
  };

  return (
    <div className="viewer3d">
      {totalFrames === 0 ? (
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
                <Scene 
                  modelUrl={modelUrl} 
                  modelUrls={modelUrls}
                  allModelUrls={allModelUrls}
                  currentFrameIndex={currentFrameIndex}
                  isPlaying={isPlaying}
                  jobId={jobId}
                />
              </Canvas>
              
              {isPreloading && (
                <div className="loading-overlay">
                  <div className="loading-spinner"></div>
                  <p>Pre-loading 3D models for smooth playback...</p>
                  <div className="progress-bar-container">
                    <div className="progress-bar-fill" style={{ width: `${preloadProgress}%` }}></div>
                  </div>
                  <p className="progress-text">{Math.round(preloadProgress)}%</p>
                </div>
              )}
              
              {loading && !isPreloading && (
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

          {multiPerson && availablePersons.length > 0 && (
            <div className="person-selector">
              <label htmlFor="person-select">View Person: </label>
              <select 
                id="person-select"
                value={selectedPerson === null ? 'all' : selectedPerson}
                onChange={handlePersonChange}
                className="person-select"
              >
                <option value="all">All Persons</option>
                {availablePersons.map(personId => (
                  <option key={personId} value={personId}>
                    Person {personId}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="viewer-controls">
            <button 
              onClick={handlePrevFrame}
              disabled={currentFrameIndex === 0 || isPlaying}
              className="control-button"
            >
              ⏮️ Prev
            </button>
            
            <div className="playback-controls">
              <button 
                onClick={handlePlayPause}
                className="control-button play-button"
                title={isPlaying ? 'Pause' : 'Play'}
              >
                {isPlaying ? '⏸️ Pause' : '▶️ Play'}
              </button>
              <button 
                onClick={handleStop}
                className="control-button"
                disabled={!isPlaying && currentFrameIndex === 0}
                title="Stop and reset"
              >
                ⏹️ Stop
              </button>
            </div>
            
            <div className="frame-slider">
              <input
                type="range"
                min="0"
                max={totalFrames - 1}
                value={currentFrameIndex}
                onChange={handleSliderChange}
                className="slider"
                disabled={isPlaying}
              />
              <div className="frame-info">
                Frame {currentFrameIndex + 1} / {totalFrames}
                {multiPerson && ` • ${availablePersons.length} person(s)`}
                {isPlaying && ` • Playing at ${playbackSpeed}x speed`}
              </div>
            </div>
            
            <div className="speed-controls">
              <label htmlFor="speed-select" className="speed-label">Speed:</label>
              <select
                id="speed-select"
                value={playbackSpeed}
                onChange={handleSpeedChange}
                className="speed-select"
                disabled={isPlaying}
              >
                <option value="0.25">0.25x</option>
                <option value="0.5">0.5x</option>
                <option value="0.75">0.75x</option>
                <option value="1.0">1.0x</option>
                <option value="1.5">1.5x</option>
                <option value="2.0">2.0x</option>
                <option value="3.0">3.0x</option>
              </select>
              <label className="loop-checkbox">
                <input
                  type="checkbox"
                  checked={loop}
                  onChange={(e) => setLoop(e.target.checked)}
                  disabled={isPlaying}
                />
                <span>Loop</span>
              </label>
            </div>
            
            <button 
              onClick={handleNextFrame}
              disabled={currentFrameIndex === totalFrames - 1 || isPlaying}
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

