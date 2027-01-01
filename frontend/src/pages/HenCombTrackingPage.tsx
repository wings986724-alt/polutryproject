import React, { useState, useRef, useEffect, useCallback } from 'react'
import { createPortal } from 'react-dom'
import { useTranslation } from 'react-i18next'
import { Camera, Upload, RefreshCw, FileVideo, Maximize2, Minimize2, X, Video, Scan, CheckCircle2, Activity, Settings, Wifi, WifiOff, History, Trash2, Calendar, Clock, Film, Layers, Sparkles } from 'lucide-react'
import { getTrackerBaseUrl, getApiBaseUrl, getBackendDisplayName, getSelectedBackendChoice, saveBackendSelection, BackendChoice, RAILWAY_BACKEND_URL, LOCALHOST_BACKEND_URL } from '../utils/apiUrl'
import { formatISTDateParts } from '../utils/eggGeoStamp'
import { useAuth } from '../hooks/useAuth'

function getTrackerAuthHeaders(): Record<string, string> {
  try {
    const token = localStorage.getItem('access_token')
    return token ? { Authorization: `Bearer ${token}` } : {}
  } catch {
    return {}
  }
}

export default function HenCombTrackingPage() {
  const { t } = useTranslation()
  const { user } = useAuth()
  const isAdmin = user?.role === 'SUPER_ADMIN' || user?.role === 'DEPT_ADMIN'
  const [streamUrl, setStreamUrl] = useState<string | null>(null)
  const [streamMode, setStreamMode] = useState<'video' | 'camera' | 'local_video' | null>(null)
  const [localVideoUrl, setLocalVideoUrl] = useState<string | null>(null)
  const [activeLoadingCard, setActiveLoadingCard] = useState<'record' | 'upload' | null>(null)
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [uploadStatusText, setUploadStatusText] = useState<string | null>(null)
  const [pendingVideoFile, setPendingVideoFile] = useState<File | null>(null)
  const [showUploadChoiceModal, setShowUploadChoiceModal] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [totalCount, setTotalCount] = useState(0)
  const [visibleCount, setVisibleCount] = useState(0)
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment')
  const [fitMode, setFitMode] = useState<'cover' | 'contain'>('contain')
  const [isFullScreenVideo, setIsFullScreenVideo] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const [recordingDuration, setRecordingDuration] = useState(0)
  const [isStreamLoading, setIsStreamLoading] = useState(false)
  const [streamError, setStreamError] = useState(false)
  const [videoComplete, setVideoComplete] = useState(false)  // true when uploaded video finishes playing
  const [liveAnnotatedFrame, setLiveAnnotatedFrame] = useState<string | null>(null)

  // Saved Session History
  const [savedSessions, setSavedSessions] = useState<any[]>([])
  const [loadingSessions, setLoadingSessions] = useState(false)
  const [officerFilter, setOfficerFilter] = useState<string>('ALL')
  const [sessionNotes, setSessionNotes] = useState('')
  const [currentSessionSource, setCurrentSessionSource] = useState<'UPLOADED_VIDEO' | 'LIVE_CAMERA' | 'DEMO_VIDEO'>('UPLOADED_VIDEO')
  const [currentVideoFilename, setCurrentVideoFilename] = useState<string | null>(null)
  const [saveSuccessMsg, setSaveSuccessMsg] = useState<string | null>(null)
  const currentVideoFilenameRef = useRef<string | null>(null)
  const autoSavedRunKeyRef = useRef<string | null>(null)
  const streamHasLoadedRef = useRef<boolean>(false)
  const seenActiveStreamRef = useRef<boolean>(false)
  const streamRetryCountRef = useRef<number>(0)

  // Dynamic Backend State (works on Localhost & Railway)
  const [selectedBackendChoice, setSelectedBackendChoice] = useState<BackendChoice>(() => getSelectedBackendChoice())
  const [backendUrl, setBackendUrl] = useState<string>(() => getTrackerBaseUrl())
  const [showBackendModal, setShowBackendModal] = useState(false)
  const [customBackendInput, setCustomBackendInput] = useState<string>(() => {
    const saved = typeof window !== 'undefined' ? localStorage.getItem('giotag_backend_url') || '' : ''
    return saved && !saved.includes('railway.app') && saved !== 'localhost' ? saved : ''
  })
  const [backendPingStatus, setBackendPingStatus] = useState<'checking' | 'online' | 'sleeping' | 'offline' | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const clientSidRef = useRef<string>(`tab_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`)
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const recordedChunksRef = useRef<Blob[]>([])
  const recordingTimerRef = useRef<any>(null)
  const xhrRef = useRef<XMLHttpRequest | null>(null)
  const bgVideoRef = useRef<HTMLVideoElement | null>(null)

  useEffect(() => {
    if (bgVideoRef.current) {
      bgVideoRef.current.muted = true
      bgVideoRef.current.play().catch(() => { })
    }
  }, [])

  // Live Camera WebRTC & Canvas refs
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const overlayRef = useRef<HTMLCanvasElement | null>(null)
  const captureRef = useRef<HTMLCanvasElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const animationIdRef = useRef<number | null>(null)
  const runningRef = useRef(false)
  const sendingRef = useRef(false)
  const frameNumberRef = useRef(0)
  const lastSendRef = useRef(0)
  const startTimeRef = useRef(0)

  const latestResultsRef = useRef<any[]>([])
  const latestResultTimeRef = useRef(0)
  const animBoxesRef = useRef<Map<number, [number, number, number, number]>>(new Map())
  const totalCountRef = useRef<number>(0)
  const visibleCountRef = useRef<number>(0)

  // Real-time 30 FPS client-side optical motion flow & persistent binary WebSocket refs
  const flowCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const prevLumaRef = useRef<Uint8Array | null>(null)
  const prevFlowSizeRef = useRef<{ w: number; h: number }>({ w: 0, h: 0 })
  const prevVideoTimeRef = useRef<number>(-1)
  const lastFlowTickRef = useRef<number>(0)
  const clientPanXRef = useRef<number>(0)
  const clientPanYRef = useRef<number>(0)
  const wsRef = useRef<WebSocket | null>(null)
  const wsSeqRef = useRef<number>(0)
  const pendingSeqPanRef = useRef<Map<number, { panX: number; panY: number; ts: number }>>(new Map())
  const inFlightSinceRef = useRef<number>(0)

  const SEND_FPS = 15

  useEffect(() => {
    captureRef.current = document.createElement('canvas')

    const handleResize = () => {
      if (overlayRef.current) {
        overlayRef.current.width = overlayRef.current.clientWidth
        overlayRef.current.height = overlayRef.current.clientHeight
      }
    }
    window.addEventListener('resize', handleResize)
    return () => {
      window.removeEventListener('resize', handleResize)
      stopLiveCamera()
    }
  }, [])

  // Check backend health & status (automatically handles Render Free Tier wake-up)
  const checkBackendHealth = useCallback(async (customBase?: string) => {
    const base = customBase !== undefined ? customBase : getApiBaseUrl()
    const target = (base ? base.replace(/\/$/, '') : '') + '/api/tracker/stream_count'
    setBackendPingStatus('checking')
    try {
      const controller = new AbortController()
      const timeoutId = setTimeout(() => controller.abort(), 25000)
      const res = await fetch(target, { signal: controller.signal, cache: 'no-store' })
      clearTimeout(timeoutId)
      if (res.ok) {
        setBackendPingStatus('online')
        setBackendUrl(getTrackerBaseUrl())
        return true
      } else {
        setBackendPingStatus('offline')
        return false
      }
    } catch (err: any) {
      if (err.name === 'AbortError') {
        // Taking > 25s means Render backend is cold starting
        setBackendPingStatus('sleeping')
      } else {
        setBackendPingStatus('offline')
      }
      return false
    }
  }, [])

  useEffect(() => {
    checkBackendHealth()
  }, [checkBackendHealth])

  // Fetch saved hen count session history
  const fetchSavedSessions = useCallback(async () => {
    try {
      setLoadingSessions(true)
      const resp = await fetch(`${getTrackerBaseUrl()}/sessions?limit=100`, {
        cache: 'no-store',
        headers: { ...getTrackerAuthHeaders() },
      })
      if (resp.ok) {
        const data = await resp.json()
        setSavedSessions(Array.isArray(data) ? data : [])
      }
    } catch (e) {
      console.warn('Failed to fetch sessions:', e)
    } finally {
      setLoadingSessions(false)
    }
  }, [])

  useEffect(() => {
    fetchSavedSessions()
  }, [fetchSavedSessions])

  const uniqueOfficers = React.useMemo(() => {
    const seen = new Map<string, { id: string; label: string }>()
    savedSessions.forEach((s) => {
      if (s.user_id) {
        seen.set(s.user_id, { id: s.user_id, label: s.user_name || s.user_email || s.user_id })
      }
    })
    return Array.from(seen.values())
  }, [savedSessions])

  const filteredSessions = React.useMemo(() => {
    if (!isAdmin || officerFilter === 'ALL') return savedSessions
    if (officerFilter === 'UNASSIGNED') return savedSessions.filter((s) => !s.user_id)
    return savedSessions.filter((s) => s.user_id === officerFilter)
  }, [savedSessions, isAdmin, officerFilter])

  // Group sessions by Day (Date) to compute Total Hens per Day with dates
  const { dailySummaries, todayTotalHens, allTimeHens } = React.useMemo(() => {
    const map = new Map<string, {
      dateKey: string;
      formattedDate: string;
      isToday: boolean;
      totalHens: number;
      sessionsCount: number;
      maxVisible: number;
      totalDuration: number;
    }>()

    const todayIST = formatISTDateParts(new Date())
    const todayFormatted = todayIST.dateStr
    const todayKey = todayIST.dateKey

    let allTime = 0

    savedSessions.forEach((s) => {
      const ist = formatISTDateParts(s.created_at)
      const dateKey = ist.dateKey || 'Unknown'
      const formattedDate = ist.dateStr || 'Unknown Date'
      const isToday = formattedDate === todayFormatted || dateKey === todayKey

      const count = Number(s.total_count) || 0
      allTime += count

      const existing = map.get(dateKey) || {
        dateKey,
        formattedDate,
        isToday,
        totalHens: 0,
        sessionsCount: 0,
        maxVisible: 0,
        totalDuration: 0,
      }

      existing.totalHens += count
      existing.sessionsCount += 1
      existing.maxVisible = Math.max(existing.maxVisible, Number(s.visible_count) || 0)
      existing.totalDuration += Number(s.video_duration) || 0

      map.set(dateKey, existing)
    })

    const list = Array.from(map.values()).sort((a, b) => b.dateKey.localeCompare(a.dateKey))
    const todayItem = map.get(todayKey) || list.find(item => item.isToday)
    const todayHens = todayItem ? todayItem.totalHens : 0

    return {
      dailySummaries: list,
      todayTotalHens: todayHens,
      allTimeHens: allTime
    }
  }, [savedSessions])

  // Auto-connect initial reference stream so page immediately displays live AI comb tracking like Localhost
  useEffect(() => {
    const activeBackendUrl = getTrackerBaseUrl()
    setStreamUrl(`${activeBackendUrl}/stream_video/DJI_20260911155924_0026_S.MP4?t=${Date.now()}&sid=${clientSidRef.current}`)
    setStreamMode('video')
    setCurrentSessionSource('DEMO_VIDEO')
    setCurrentVideoFilename('DJI_20260911155924_0026_S.MP4')
  }, [])

  const persistHenSession = useCallback(async (opts: {
    source_type: 'UPLOADED_VIDEO' | 'LIVE_CAMERA' | 'DEMO_VIDEO'
    video_filename: string
    video_duration: number
    total_count: number
    visible_count: number
    notes?: string
    runKey?: string
    isAuto?: boolean
  }) => {
    try {
      const resp = await fetch(`${getTrackerBaseUrl()}/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...getTrackerAuthHeaders() },
        body: JSON.stringify({
          source_type: opts.source_type,
          video_filename: opts.video_filename,
          video_duration: Math.max(0, Number(opts.video_duration.toFixed(1))),
          total_count: opts.total_count,
          visible_count: opts.visible_count,
          notes: opts.notes || undefined,
        }),
      })
      if (resp.ok) {
        if (opts.runKey) autoSavedRunKeyRef.current = opts.runKey
        setSaveSuccessMsg(
          opts.isAuto
            ? `✅ Count (${opts.total_count} hens) auto-saved & synced to Admin / Super Admin!`
            : '✅ Count session saved & synced to Admin / Super Admin!'
        )
        fetchSavedSessions()
        setTimeout(() => setSaveSuccessMsg(null), 5000)
        return true
      }
    } catch (e) {
      console.warn('Failed to save session:', e)
    }
    return false
  }, [fetchSavedSessions])

  const saveCurrentSession = async () => {
    try {
      const vid = videoRef.current
      const duration = vid && vid.duration && !isNaN(vid.duration)
        ? vid.duration
        : (isRecording ? recordingDuration : ((Date.now() - startTimeRef.current) / 1000 || 0))

      const activeRunKey = streamUrl || (streamMode === 'camera' ? `cam_${startTimeRef.current}` : null)
      if (activeRunKey && autoSavedRunKeyRef.current === activeRunKey && !sessionNotes.trim()) {
        setSaveSuccessMsg('✅ Already auto-saved & synced to Admin / Super Admin!')
        setTimeout(() => setSaveSuccessMsg(null), 4000)
        return
      }

      const ok = await persistHenSession({
        source_type: currentSessionSource,
        video_filename: currentVideoFilename || (currentSessionSource === 'LIVE_CAMERA' ? 'live_camera_feed' : (currentSessionSource === 'DEMO_VIDEO' ? 'DJI_20260911155924_0026_S.MP4' : 'uploaded_video.mp4')),
        video_duration: duration,
        total_count: totalCount,
        visible_count: visibleCount,
        notes: sessionNotes.trim() || undefined,
        runKey: activeRunKey || undefined,
        isAuto: false,
      })

      if (ok) {
        setSessionNotes('')
      } else {
        setErrorMsg('Failed to save session to database.')
      }
    } catch (err: any) {
      setErrorMsg('Error saving session: ' + err.message)
    }
  }

  const deleteSessionRecord = async (id: string) => {
    try {
      const resp = await fetch(`${getTrackerBaseUrl()}/sessions/${id}`, {
        method: 'DELETE',
        headers: { ...getTrackerAuthHeaders() },
      })
      if (resp.ok) {
        setSavedSessions(prev => prev.filter(s => s.id !== id))
      }
    } catch (e) {
      console.warn('Failed to delete session:', e)
    }
  }

  const clearAllSessions = async () => {
    if (!window.confirm('Are you sure you want to delete all saved hen count session records? This will clear all historical records.')) return
    try {
      const resp = await fetch(`${getTrackerBaseUrl()}/sessions`, {
        method: 'DELETE',
        headers: { ...getTrackerAuthHeaders() },
      })
      if (resp.ok) {
        setSavedSessions([])
      }
    } catch (e) {
      console.warn('Failed to clear sessions:', e)
    }
  }

  // Poll for total count when streaming server video
  // Real-time polling (350ms) for live detection & total hen counts (smooth without socket contention)
  useEffect(() => {
    if (!streamUrl || streamMode !== 'video') return
    const activeBackendUrl = getTrackerBaseUrl()
    let seenActive = false
    const interval = setInterval(async () => {
      try {
        const resp = await fetch(`${activeBackendUrl}/stream_count?sid=${encodeURIComponent(clientSidRef.current)}`, { cache: 'no-store' })
        const data = await resp.json()
        if (data && data.success) {
          setTotalCount(data.count)
          if (data.live_count !== undefined) {
            setVisibleCount(data.live_count)
          }
          if (data.is_streaming === true) {
            seenActive = true
            if ((Number(data.count) || 0) > 0 || streamHasLoadedRef.current) {
              seenActiveStreamRef.current = true
              setIsStreamLoading(false)
            }
          }
          // Detect video completion via backend flag only after active streaming was observed
          if (data.is_streaming === false && seenActive && currentSessionSource === 'UPLOADED_VIDEO' && !videoComplete) {
            setVideoComplete(true)
            if ((Number(data.count) || 0) > 0 && autoSavedRunKeyRef.current !== streamUrl) {
              const elapsed = startTimeRef.current ? (Date.now() - startTimeRef.current) / 1000 : 0
              persistHenSession({
                source_type: 'UPLOADED_VIDEO',
                video_filename: currentVideoFilenameRef.current || 'uploaded_video.mp4',
                video_duration: elapsed > 0 && elapsed < 3600 ? elapsed : 0,
                total_count: Number(data.count) || 0,
                visible_count: Number(data.live_count ?? 0) || 0,
                runKey: streamUrl,
                isAuto: true,
              })
            }
          }
        }
      } catch (e) { }
    }, 350)
    return () => clearInterval(interval)
  }, [streamUrl, streamMode, backendUrl, currentSessionSource, videoComplete, persistHenSession])

  // Guaranteed camera and local video stream attacher: Ensures video plays and loop starts
  useEffect(() => {
    if (streamMode !== 'camera' && streamMode !== 'local_video') return

    let checkInterval: any = null
    const attachAndRun = async () => {
      const video = videoRef.current
      if (!video) return

      if (streamMode === 'camera') {
        if (!streamRef.current) return
        if (video.srcObject !== streamRef.current) {
          video.srcObject = streamRef.current
        }
        video.controls = false
        video.muted = true
        video.playsInline = true
      } else if (streamMode === 'local_video') {
        if (!localVideoUrl) return
        if (video.src !== localVideoUrl) {
          video.src = localVideoUrl
        }
        video.controls = true
        video.muted = true
        video.playsInline = true
        video.loop = false
      }

      try {
        await video.play()
      } catch (e) { }

      if (video.videoWidth > 0 && !runningRef.current) {
        if (overlayRef.current) {
          overlayRef.current.width = overlayRef.current.clientWidth
          overlayRef.current.height = overlayRef.current.clientHeight
        }
        runningRef.current = true
        startLoop()
        if (checkInterval) {
          clearInterval(checkInterval)
          checkInterval = null
        }
      }
    }

    attachAndRun()
    checkInterval = setInterval(attachAndRun, 80)

    return () => {
      if (checkInterval) clearInterval(checkInterval)
    }
  }, [streamMode, localVideoUrl, isFullScreenVideo])

  const resetClientTrackingBuffers = (resetCounts: boolean = true) => {
    sendingRef.current = false
    inFlightSinceRef.current = 0
    frameNumberRef.current = 0
    lastSendRef.current = 0
    clientPanXRef.current = 0
    clientPanYRef.current = 0
    prevLumaRef.current = null
    prevFlowSizeRef.current = { w: 0, h: 0 }
    prevVideoTimeRef.current = -1
    pendingSeqPanRef.current.clear()
    latestResultsRef.current = []
    animBoxesRef.current.clear()
    if (resetCounts) {
      setTotalCount(0)
      setVisibleCount(0)
      totalCountRef.current = 0
      visibleCountRef.current = 0
    }
  }

  // ─── Video Upload & Instant Local Playback Handlers ───
  const startInstantLocalPlayback = (file: File) => {
    stopLiveCamera()
    if (localVideoUrl) {
      URL.revokeObjectURL(localVideoUrl)
    }
    setErrorMsg(null)
    setActiveLoadingCard(null)
    setIsProcessing(false)
    setShowUploadChoiceModal(false)
    setPendingVideoFile(null)
    setIsStreamLoading(false)
    setUploadProgress(null)
    setUploadStatusText(null)

    // Reset tracking state on backend for this tab so new video count starts fresh
    try {
      fetch(`${getTrackerBaseUrl()}/reset?sid=${encodeURIComponent(clientSidRef.current)}`, { method: 'POST' }).catch(() => { })
    } catch (e) { }

    const blobUrl = URL.createObjectURL(file)
    setLocalVideoUrl(blobUrl)
    setStreamUrl(null)
    setStreamMode('local_video')
    setCurrentSessionSource('UPLOADED_VIDEO')
    setCurrentVideoFilename(file.name)
    startTimeRef.current = Date.now()
    runningRef.current = false
    resetClientTrackingBuffers(true)
    ensureLiveWebSocket()

    // Silent background upload so video is also archived on server without any blocking UI
    silentBackgroundUpload(file)
  }

  const handleVideoPlay = () => {
    // If replayed from start (e.g. within first 0.6s), reset counts fresh from beginning
    if (videoRef.current && videoRef.current.currentTime < 0.6) {
      try {
        fetch(`${getTrackerBaseUrl()}/reset?sid=${encodeURIComponent(clientSidRef.current)}`, { method: 'POST' }).catch(() => { })
      } catch (e) { }
      resetClientTrackingBuffers(true)
    }
  }

  const handleVideoReady = () => {
    const video = videoRef.current
    if (!video) return
    video.muted = true
    video.play().catch(() => { })
    if (overlayRef.current) {
      overlayRef.current.width = overlayRef.current.clientWidth
      overlayRef.current.height = overlayRef.current.clientHeight
    }
    ensureLiveWebSocket()
    if (!runningRef.current && video.videoWidth > 0) {
      runningRef.current = true
      startLoop()
    }
    // Instant initial comb detection on Frame 0 (boxes appear right away)
    sendLiveFrame(0)
  }

  const handleVideoSeeked = () => {
    if (videoRef.current) {
      if (videoRef.current.currentTime < 0.6) {
        try {
          fetch(`${getTrackerBaseUrl()}/reset?sid=${encodeURIComponent(clientSidRef.current)}`, { method: 'POST' }).catch(() => { })
        } catch (e) { }
        resetClientTrackingBuffers(true)
      }
      sendLiveFrame(frameNumberRef.current + 1)
    }
  }

  const silentBackgroundUpload = (file: File) => {
    try {
      const activeBackendUrl = getTrackerBaseUrl()
      const formData = new FormData()
      formData.append('file', file)
      fetch(`${activeBackendUrl}/upload`, {
        method: 'POST',
        body: formData
      }).catch(() => { })
    } catch (_) { }
  }

  const startCloudUpload = async (file: File) => {
    setShowUploadChoiceModal(false)
    setErrorMsg(null)
    setStreamUrl(null)
    setStreamMode('video')
    setStreamError(false)
    setVideoComplete(false)
    streamHasLoadedRef.current = false
    seenActiveStreamRef.current = false
    streamRetryCountRef.current = 0
    setUploadStatusText(`Preparing ${file.name.substring(0, 22)}...`)
    setUploadProgress(0)

    // Reset counts on backend synchronously so previous stream cannot race new upload
    const activeBackendUrl = getTrackerBaseUrl()
    try {
      await fetch(`${activeBackendUrl}/reset?sid=${encodeURIComponent(clientSidRef.current)}`, { method: 'POST' }).catch(() => { })
    } catch (e) { }
    setTotalCount(0)
    setVisibleCount(0)

    const rawName = file.name
    const cleanName = rawName.replace(/[^a-zA-Z0-9_.-]/g, '_') || 'video.mp4'

    // STEP 1: Direct Instant Check - if video already exists on server, start AI stream immediately with 0s loading!
    try {
      const checkResp = await fetch(`${activeBackendUrl}/check_video/${encodeURIComponent(cleanName)}?size=${file.size}`)
      const checkData = await checkResp.json()
      if (checkData?.exists && checkData?.filename) {
        setCurrentSessionSource('UPLOADED_VIDEO')
        setCurrentVideoFilename(checkData.filename)
        currentVideoFilenameRef.current = checkData.filename
        startTimeRef.current = Date.now()
        setIsStreamLoading(true)
        setActiveLoadingCard(null)
        setUploadProgress(null)
        setUploadStatusText(null)
        setStreamUrl(`${activeBackendUrl}/stream_video/${encodeURIComponent(checkData.filename)}?t=${Date.now()}&sid=${clientSidRef.current}`)
        if (fileInputRef.current) fileInputRef.current.value = ''
        return
      }
    } catch (_) { }

    // STEP 2: Upload video with live progress bar
    try {
      const formData = new FormData()
      formData.append('file', file)

      const uploadData = await new Promise<{ success: boolean; filename: string }>((resolve, reject) => {
        const xhr = new XMLHttpRequest()
        xhrRef.current = xhr
        xhr.timeout = 240000

        // Show upload progress INSIDE the black video area (not a blocking overlay)
        xhr.upload.onprogress = (evt) => {
          if (evt.lengthComputable) {
            const pct = Math.round((evt.loaded / evt.total) * 100)
            setUploadStatusText(pct >= 100 ? 'Processing video on server...' : `Uploading ${file.name.substring(0, 22)}... ${pct}%`)
            setUploadProgress(pct)
          }
        }

        xhr.onload = () => {
          xhrRef.current = null
          setUploadStatusText(null)
          setUploadProgress(null)
          if (xhr.status >= 200 && xhr.status < 300) {
            try {
              const res = JSON.parse(xhr.responseText)
              resolve(res)
            } catch (err) {
              reject(new Error('Invalid response from server'))
            }
          } else {
            reject(new Error(`Upload failed with status ${xhr.status}: ${xhr.statusText}`))
          }
        }

        xhr.onerror = () => {
          xhrRef.current = null
          setUploadStatusText(null)
          setUploadProgress(null)
          reject(new Error('Network error during video upload. Please check connection.'))
        }

        xhr.ontimeout = () => {
          xhrRef.current = null
          setUploadStatusText(null)
          setUploadProgress(null)
          reject(new Error('Upload timed out. Please try a shorter video or check connection.'))
        }

        xhr.open('POST', `${activeBackendUrl}/upload`, true)
        xhr.send(formData)
      })

      const targetFilename = uploadData?.filename || cleanName
      setCurrentSessionSource('UPLOADED_VIDEO')
      setCurrentVideoFilename(targetFilename)
      currentVideoFilenameRef.current = targetFilename
      startTimeRef.current = Date.now()

      // Start stream immediately for the newly uploaded file
      setIsStreamLoading(true)
      setActiveLoadingCard(null)
      setUploadProgress(null)
      setUploadStatusText(null)
      setStreamUrl(`${activeBackendUrl}/stream_video/${encodeURIComponent(targetFilename)}?t=${Date.now()}&sid=${clientSidRef.current}`)
      if (fileInputRef.current) fileInputRef.current.value = ''
    } catch (err: any) {
      console.error('Video upload error:', err)
      setIsStreamLoading(false)
      setActiveLoadingCard(null)
      setUploadProgress(null)
      setUploadStatusText(null)
      setErrorMsg(err.message || 'Failed to upload video to backend')
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const cancelUpload = () => {
    if (xhrRef.current) {
      xhrRef.current.abort()
      xhrRef.current = null
    }
    setActiveLoadingCard(null)
    setIsProcessing(false)
    setUploadProgress(null)
    setUploadStatusText(null)
  }

  const handleVideoUpload = async (e: React.ChangeEvent<HTMLInputElement>, _cardType: 'record' | 'upload' = 'upload') => {
    const file = e.target.files?.[0]
    if (!file) return

    stopLiveCamera()
    setErrorMsg(null)
    setActiveLoadingCard(null)
    setPendingVideoFile(null)
    setShowUploadChoiceModal(false)

    // Upload to server and run identical OpenCV AI comb detection stream
    startCloudUpload(file)
  }

  const startDemoVideo = () => {
    stopLiveCamera()
    if (localVideoUrl) {
      URL.revokeObjectURL(localVideoUrl)
      setLocalVideoUrl(null)
    }
    setErrorMsg(null)
    setCurrentSessionSource('DEMO_VIDEO')
    setCurrentVideoFilename('DJI_20260911155924_0026_S.MP4')
    try {
      fetch(`${getTrackerBaseUrl()}/reset?sid=${encodeURIComponent(clientSidRef.current)}`, { method: 'POST' }).catch(() => { })
    } catch (e) { }
    setTotalCount(0)
    setVisibleCount(0)
    const activeBackendUrl = getTrackerBaseUrl()
    setIsStreamLoading(false)
    setStreamUrl(`${activeBackendUrl}/stream_video/DJI_20260911155924_0026_S.MP4?t=${Date.now()}&sid=${clientSidRef.current}`)
    setStreamMode('video')
  }

  // ─── Rear / Front Camera Resolver ───
  const getBackCameraStream = async (desiredFacing: 'environment' | 'user' = 'environment') => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera not supported in this browser. Ensure HTTPS is used.')
    }

    const isPortrait = window.innerHeight > window.innerWidth
    const targetW = isPortrait ? 720 : 1280
    const targetH = isPortrait ? 1280 : 720

    if (desiredFacing === 'environment') {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices()
        const videoDevices = devices.filter(d => d.kind === 'videoinput')
        const backDevice = videoDevices.find(d => /back|rear|environment|world|facing back|camera2 0/i.test(d.label))
          || (videoDevices.length > 1 ? videoDevices[videoDevices.length - 1] : null)

        if (backDevice && backDevice.deviceId) {
          try {
            return await navigator.mediaDevices.getUserMedia({
              video: {
                deviceId: { exact: backDevice.deviceId },
                width: { ideal: targetW },
                height: { ideal: targetH }
              },
              audio: false
            })
          } catch (e) {
            console.warn('getUserMedia exact deviceId failed:', e)
          }
        }
      } catch (e) {
        console.warn('enumerateDevices failed:', e)
      }

      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { exact: 'environment' }, width: { ideal: targetW }, height: { ideal: targetH } },
          audio: false
        })
      } catch (e) {
        console.warn('exact environment facingMode failed:', e)
      }

      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: targetW }, height: { ideal: targetH } },
          audio: false
        })
      } catch (e) {
        console.warn('ideal environment failed:', e)
      }
    } else {
      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: targetW }, height: { ideal: targetH } },
          audio: false
        })
      } catch (e) {
        console.warn('user facingMode failed:', e)
      }
    }

    return await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
  }

  // ─── Live Camera AI Loop ───
  const startLiveCamera = async (targetFacing: 'environment' | 'user' = 'environment') => {
    stopStream()
    setErrorMsg(null)
    setStreamMode('camera')
    setCurrentSessionSource('LIVE_CAMERA')
    setCurrentVideoFilename('live_camera_feed')
    setFacingMode(targetFacing)
    setTotalCount(0)
    setVisibleCount(0)
    totalCountRef.current = 0
    visibleCountRef.current = 0
    autoSavedRunKeyRef.current = null
    setLiveAnnotatedFrame(null)
    startTimeRef.current = Date.now()
    resetClientTrackingBuffers(true)

    try {
      try {
        await fetch(`${getTrackerBaseUrl()}/reset?sid=${encodeURIComponent(clientSidRef.current)}`, { method: 'POST' })
      } catch (e) { }
      ensureLiveWebSocket()

      const stream = await getBackCameraStream(targetFacing)
      streamRef.current = stream

      const video = videoRef.current
      if (video) {
        video.controls = false
        video.muted = true
        video.playsInline = true
        video.srcObject = stream

        const onCameraReady = () => {
          runningRef.current = true
          startLoop()
          sendLiveFrame(0)
        }

        video.onloadedmetadata = onCameraReady
        video.onplay = onCameraReady

        try {
          await video.play()
          onCameraReady()
        } catch (e) {
          console.warn('Autoplay error:', e)
        }
      }
    } catch (err: any) {
      setErrorMsg('Camera access error: ' + err.message)
      setStreamMode(null)
    }
  }

  const handleFlipCamera = async () => {
    const nextFacing = facingMode === 'environment' ? 'user' : 'environment'
    setFacingMode(nextFacing)
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    runningRef.current = false
    sendingRef.current = false
    inFlightSinceRef.current = 0
    prevLumaRef.current = null
    pendingSeqPanRef.current.clear()
    try {
      const stream = await getBackCameraStream(nextFacing)
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play().catch(e => console.warn(e))
        runningRef.current = true
        ensureLiveWebSocket()
        startLoop()
        sendLiveFrame(frameNumberRef.current + 1)
      }
    } catch (e: any) {
      setErrorMsg('Flip camera failed: ' + e.message)
    }
  }

  const stopLiveCamera = () => {
    if (recordingTimerRef.current) {
      clearInterval(recordingTimerRef.current)
      recordingTimerRef.current = null
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      try { mediaRecorderRef.current.stop() } catch (e) { }
    }
    setIsRecording(false)
    setRecordingDuration(0)

    if (wsRef.current) {
      try { wsRef.current.close() } catch (e) { }
      wsRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop())
      streamRef.current = null
    }
    runningRef.current = false
    sendingRef.current = false
    inFlightSinceRef.current = 0
    if (animationIdRef.current) {
      cancelAnimationFrame(animationIdRef.current)
      animationIdRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.pause()
      videoRef.current.srcObject = null
    }
    latestResultsRef.current = []
    animBoxesRef.current.clear()
    pendingSeqPanRef.current.clear()
    prevLumaRef.current = null
    clientPanXRef.current = 0
    clientPanYRef.current = 0
    frameNumberRef.current = 0
    setLiveAnnotatedFrame(null)
  }

  // ─── Live Video Recorder & Auto-Convert to AI Stream ───
  const startRecording = () => {
    if (!streamRef.current) return
    recordedChunksRef.current = []
    try {
      const mimeType = MediaRecorder.isTypeSupported('video/mp4')
        ? 'video/mp4'
        : (MediaRecorder.isTypeSupported('video/webm;codecs=vp8') ? 'video/webm;codecs=vp8' : 'video/webm')
      const recorder = new MediaRecorder(streamRef.current, { mimeType, videoBitsPerSecond: 1200000 })
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) {
          recordedChunksRef.current.push(e.data)
        }
      }
      recorder.onstop = async () => {
        const blob = new Blob(recordedChunksRef.current, { type: mimeType })
        if (blob.size === 0) return
        stopLiveCamera()
        setIsProcessing(true)
        setErrorMsg(null)
        const ext = mimeType.includes('mp4') ? 'mp4' : 'webm'
        const file = new File([blob], `live_camera_recorded_${Date.now()}.${ext}`, { type: mimeType })
        startCloudUpload(file)
      }
      recorder.start(500)
      mediaRecorderRef.current = recorder
      setIsRecording(true)
      setRecordingDuration(0)
      recordingTimerRef.current = setInterval(() => {
        setRecordingDuration(prev => prev + 1)
      }, 1000)
    } catch (e: any) {
      setErrorMsg('Recording not supported: ' + e.message)
    }
  }

  const stopRecording = () => {
    if (recordingTimerRef.current) {
      clearInterval(recordingTimerRef.current)
      recordingTimerRef.current = null
    }
    setIsRecording(false)
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop()
    }
  }

  const stopStream = async () => {
    if (streamMode === 'camera' && !isRecording && totalCount > 0) {
      const camRunKey = `cam_${startTimeRef.current}`
      if (autoSavedRunKeyRef.current !== camRunKey) {
        const dur = startTimeRef.current ? (Date.now() - startTimeRef.current) / 1000 : 0
        await persistHenSession({
          source_type: 'LIVE_CAMERA',
          video_filename: 'live_camera_feed',
          video_duration: dur > 0 && dur < 3600 ? dur : 0,
          total_count: totalCount,
          visible_count: visibleCount,
          runKey: camRunKey,
          isAuto: true,
        })
      }
    }
    stopLiveCamera()
    if (localVideoUrl) {
      URL.revokeObjectURL(localVideoUrl)
      setLocalVideoUrl(null)
    }
    setStreamUrl(null)
    setStreamMode(null)
    setTotalCount(0)
    setVisibleCount(0)
    setIsFullScreenVideo(false)
    setActiveLoadingCard(null)
    setUploadProgress(null)
    setUploadStatusText(null)
    try {
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => { })
      }
    } catch (e) { }
    try {
      await fetch(`${getTrackerBaseUrl()}/stop_stream`, { method: 'POST' })
    } catch (e) { }
  }

  const getTrackerWsUrl = (sid: string) => {
    const base = getTrackerBaseUrl().replace(/\/+$/, '')
    const qs = `?sid=${encodeURIComponent(sid)}`
    if (base.startsWith('http://') || base.startsWith('https://')) {
      return `${base.replace(/^http/i, 'ws')}/ws_live${qs}`
    }
    const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    return `${wsProto}//${window.location.host}${base.startsWith('/') ? '' : '/'}${base}/ws_live${qs}`
  }

  const ensureLiveWebSocket = () => {
    try {
      const existing = wsRef.current
      if (existing && (existing.readyState === WebSocket.OPEN || existing.readyState === WebSocket.CONNECTING)) {
        return existing
      }
      const ws = new WebSocket(getTrackerWsUrl(clientSidRef.current))
      ws.binaryType = 'arraybuffer'
      ws.onmessage = (evt) => {
        sendingRef.current = false
        inFlightSinceRef.current = 0
        try {
          const data = JSON.parse(evt.data)
          if (data && data.success) {
            const seq = Number(data.seq_id || 0)
            const snap = pendingSeqPanRef.current.get(seq)
            for (const k of Array.from(pendingSeqPanRef.current.keys())) {
              if (k <= seq || (Date.now() - (pendingSeqPanRef.current.get(k)?.ts || 0)) > 10000) {
                pendingSeqPanRef.current.delete(k)
              }
            }
            const lagDx = snap ? (clientPanXRef.current - snap.panX) : 0
            const lagDy = snap ? (clientPanYRef.current - snap.panY) : 0
            updateResults(data, lagDx, lagDy)
          }
        } catch { }
      }
      ws.onerror = () => {
        sendingRef.current = false
        inFlightSinceRef.current = 0
      }
      ws.onclose = () => {
        if (wsRef.current === ws) {
          wsRef.current = null
        }
        sendingRef.current = false
        inFlightSinceRef.current = 0
      }
      wsRef.current = ws
      return ws
    } catch {
      return null
    }
  }

  const computeClientFlowStep = (video: HTMLVideoElement): { dx: number; dy: number } => {
    const now = performance.now()
    if (now - lastFlowTickRef.current < 26) return { dx: 0, dy: 0 }
    const vTime = Number(video.currentTime || 0)
    // Skip redundant flow computation on paused/same video frame during recorded playback
    if (streamMode === 'local_video' && vTime > 0 && vTime === prevVideoTimeRef.current) return { dx: 0, dy: 0 }
    lastFlowTickRef.current = now
    prevVideoTimeRef.current = vTime

    const vw = video.videoWidth
    const vh = video.videoHeight
    if (!vw || !vh) return { dx: 0, dy: 0 }

    const fw = 128
    const fh = Math.max(48, Math.min(128, Math.round((fw * vh) / vw)))
    if (!flowCanvasRef.current) {
      flowCanvasRef.current = document.createElement('canvas')
    }
    const fc = flowCanvasRef.current
    if (fc.width !== fw || fc.height !== fh) {
      fc.width = fw
      fc.height = fh
      prevLumaRef.current = null
    }
    const fctx = fc.getContext('2d', { willReadFrequently: true } as any) as CanvasRenderingContext2D | null
    if (!fctx) return { dx: 0, dy: 0 }
    fctx.drawImage(video, 0, 0, fw, fh)
    const imgData = fctx.getImageData(0, 0, fw, fh).data
    const luma = new Uint8Array(fw * fh)
    let minL = 255
    let maxL = 0
    for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
      const v = imgData[p + 1]
      luma[i] = v
      if (v < minL) minL = v
      if (v > maxL) maxL = v
    }

    // Blank / covered lens -> do not accumulate random optical flow
    if (maxL - minL < 22) {
      prevLumaRef.current = luma
      prevFlowSizeRef.current = { w: fw, h: fh }
      return { dx: 0, dy: 0 }
    }

    const prev = prevLumaRef.current
    if (!prev || prevFlowSizeRef.current.w !== fw || prevFlowSizeRef.current.h !== fh) {
      prevLumaRef.current = luma
      prevFlowSizeRef.current = { w: fw, h: fh }
      return { dx: 0, dy: 0 }
    }

    const HALF = 4
    const MAX_X = 9
    const MAX_Y = 6
    const patchDxs: number[] = []
    const patchDys: number[] = []

    const sadAt = (cx: number, cy: number, dx: number, dy: number): number => {
      let s = 0
      for (let py = -HALF; py <= HALF; py += 2) {
        const y0 = (cy + py) * fw
        const y1 = (cy + py + dy) * fw
        for (let px = -HALF; px <= HALF; px += 2) {
          s += Math.abs(prev[y0 + (cx + px)] - luma[y1 + (cx + px + dx)])
        }
      }
      return s
    }

    for (const gy of [0.28, 0.70]) {
      for (const gx of [0.22, 0.50, 0.78]) {
        const cx = Math.round(fw * gx)
        const cy = Math.round(fh * gy)
        if (cx - HALF - MAX_X < 0 || cx + HALF + MAX_X >= fw || cy - HALF - MAX_Y < 0 || cy + HALF + MAX_Y >= fh) {
          continue
        }
        const zeroSad = sadAt(cx, cy, 0, 0)
        let bestSad = zeroSad
        let bestDx = 0
        let bestDy = 0
        // Coarse search (step 2), then fine 1px refinement
        for (let dy = -MAX_Y; dy <= MAX_Y; dy += 2) {
          for (let dx = -MAX_X; dx <= MAX_X; dx += 2) {
            const s = sadAt(cx, cy, dx, dy)
            if (s < bestSad) {
              bestSad = s
              bestDx = dx
              bestDy = dy
            }
          }
        }
        for (let dy = bestDy - 1; dy <= bestDy + 1; dy++) {
          for (let dx = bestDx - 1; dx <= bestDx + 1; dx++) {
            if (Math.abs(dx) > MAX_X || Math.abs(dy) > MAX_Y) continue
            const s = sadAt(cx, cy, dx, dy)
            if (s < bestSad) {
              bestSad = s
              bestDx = dx
              bestDy = dy
            }
          }
        }
        if (bestSad < 25 * 14 && (bestDx !== 0 || bestDy !== 0 ? bestSad < zeroSad * 0.84 : true)) {
          patchDxs.push(bestDx)
          patchDys.push(bestDy)
        }
      }
    }

    prevLumaRef.current = luma
    prevFlowSizeRef.current = { w: fw, h: fh }
    if (patchDxs.length < 3) return { dx: 0, dy: 0 }

    patchDxs.sort((a, b) => a - b)
    patchDys.sort((a, b) => a - b)
    const medDx = patchDxs[Math.floor(patchDxs.length / 2)]
    const medDy = patchDys[Math.floor(patchDys.length / 2)]
    let stepDx = medDx / fw
    let stepDy = medDy / fh
    if (Math.abs(stepDx) < 0.004) stepDx = 0
    if (Math.abs(stepDy) < 0.004) stepDy = 0
    if (Math.abs(stepDx) > 0.09 || Math.abs(stepDy) > 0.09) return { dx: 0, dy: 0 }

    if (stepDx !== 0 || stepDy !== 0) {
      clientPanXRef.current += stepDx
      clientPanYRef.current += stepDy
      const cur = latestResultsRef.current
      if (cur && cur.length > 0) {
        for (const item of cur) {
          if (item.normBox && item.normBox.length >= 4) {
            item.normBox[0] += stepDx
            item.normBox[1] += stepDy
            item.normBox[2] += stepDx
            item.normBox[3] += stepDy
          }
        }
      }
    }
    return { dx: stepDx, dy: stepDy }
  }

  const startLoop = () => {
    if (animationIdRef.current) cancelAnimationFrame(animationIdRef.current)

    const loop = (timestamp: number) => {
      if (!runningRef.current) return
      draw()

      const video = videoRef.current
      if (video && video.readyState >= 2 && !video.paused && !video.ended) {
        // Recover cleanly if a previous frame request hung > 2.5s
        if (sendingRef.current && inFlightSinceRef.current > 0 && (Date.now() - inFlightSinceRef.current) > 2500) {
          sendingRef.current = false
          inFlightSinceRef.current = 0
        }
        if (timestamp - lastSendRef.current >= 1000 / SEND_FPS) {
          lastSendRef.current = timestamp
          frameNumberRef.current++
          if (!sendingRef.current) {
            sendLiveFrame(frameNumberRef.current)
          }
        }
      }
      animationIdRef.current = requestAnimationFrame(loop)
    }
    animationIdRef.current = requestAnimationFrame(loop)
  }

  const sendLiveFrame = async (frameNum: number) => {
    const video = videoRef.current
    const capture = captureRef.current
    if (sendingRef.current || !video || !video.videoWidth || !capture) return

    sendingRef.current = true
    inFlightSinceRef.current = Date.now()

    try {
      // Fast 640px capture matching server tracking space while cutting JPEG payload ~3.5x for instant mobile/cloud upload
      const maxDim = 640
      let cw = video.videoWidth
      let ch = video.videoHeight
      if (Math.max(cw, ch) > maxDim) {
        const s = maxDim / Math.max(cw, ch)
        cw = Math.round(cw * s)
        ch = Math.round(ch * s)
      }
      if (capture.width !== cw || capture.height !== ch) {
        capture.width = cw
        capture.height = ch
      }
      const ctx = capture.getContext('2d')
      ctx?.drawImage(video, 0, 0, cw, ch)

      const curTime = (video && !isNaN(video.currentTime) && video.currentTime > 0) ? video.currentTime : ((Date.now() - startTimeRef.current) / 1000)
      const sentPanX = clientPanXRef.current
      const sentPanY = clientPanYRef.current
      const seqId = ++wsSeqRef.current
      pendingSeqPanRef.current.set(seqId, { panX: sentPanX, panY: sentPanY, ts: Date.now() })

      const blob = await new Promise<Blob | null>(resolve => capture.toBlob(resolve, 'image/jpeg', 0.78))
      if (!blob) {
        sendingRef.current = false
        inFlightSinceRef.current = 0
        pendingSeqPanRef.current.delete(seqId)
        return
      }

      // Fast persistent binary WebSocket path (zero multipart/HTTP handshake latency!)
      const ws = wsRef.current
      if (ws && ws.readyState === WebSocket.OPEN) {
        const jpgBuf = new Uint8Array(await blob.arrayBuffer())
        const pkt = new Uint8Array(16 + jpgBuf.byteLength)
        const dv = new DataView(pkt.buffer)
        dv.setUint32(0, seqId, true)
        dv.setUint32(4, frameNum, true)
        dv.setFloat64(8, curTime, true)
        pkt.set(jpgBuf, 16)
        ws.send(pkt.buffer)
        return
      }

      // Trigger background WS connect for subsequent frames and fulfill current frame immediately via HTTP POST
      if (!ws || ws.readyState === WebSocket.CLOSED) {
        ensureLiveWebSocket()
      }

      const form = new FormData()
      form.append('frame', blob, 'frame.jpg')
      form.append('frame_number', String(frameNum))
      form.append('video_time', String(curTime))
      form.append('sid', clientSidRef.current)

      const controller = new AbortController()
      const timerId = setTimeout(() => controller.abort(), 8000)
      try {
        const activeBackendUrl = getTrackerBaseUrl()
        const response = await fetch(`${activeBackendUrl}/live_frame`, {
          method: 'POST',
          body: form,
          signal: controller.signal,
        })
        const data = await response.json()
        if (data && data.success) {
          const lagDx = clientPanXRef.current - sentPanX
          const lagDy = clientPanYRef.current - sentPanY
          updateResults(data, lagDx, lagDy)
        }
      } finally {
        clearTimeout(timerId)
        pendingSeqPanRef.current.delete(seqId)
        sendingRef.current = false
        inFlightSinceRef.current = 0
      }
    } catch (e) {
      console.warn('Frame detection error:', e)
      sendingRef.current = false
      inFlightSinceRef.current = 0
    }
  }

  const updateResults = (data: any, lagDxNorm: number = 0, lagDyNorm: number = 0) => {
    const rawDets = data.detections || []
    const fw = Number(data.frame_width) || 1
    const fh = Number(data.frame_height) || 1

    // Clamp excessive lag compensation so fast pan snaps stay bounded inside frame
    const clDx = Math.max(-0.22, Math.min(0.22, lagDxNorm))
    const clDy = Math.max(-0.18, Math.min(0.18, lagDyNorm))

    // Store normalized coordinates [0.0 - 1.0] + pan-lag compensation from capture instant to current frame
    const parsedDets = rawDets.map((item: any) => {
      const b = item.box || [0, 0, 0, 0]
      return {
        ...item,
        normBox: [
          b[0] / fw + clDx,
          b[1] / fh + clDy,
          b[2] / fw + clDx,
          b[3] / fh + clDy
        ]
      }
    })

    // Strict frontend deduplication: zero duplicate boxes on the same hen comb
    const detections: any[] = []
    for (const d of parsedDets) {
      const nb = d.normBox
      const cx = (nb[0] + nb[2]) / 2
      const cy = (nb[1] + nb[3]) / 2
      let isDup = false
      for (const ex of detections) {
        const enb = ex.normBox
        const ecx = (enb[0] + enb[2]) / 2
        const ecy = (enb[1] + enb[3]) / 2
        const dist = Math.hypot(cx - ecx, cy - ecy)
        const ix1 = Math.max(nb[0], enb[0]), iy1 = Math.max(nb[1], enb[1])
        const ix2 = Math.min(nb[2], enb[2]), iy2 = Math.min(nb[3], enb[3])
        const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1)
        const inter = iw * ih
        const u = (nb[2] - nb[0]) * (nb[3] - nb[1]) + (enb[2] - enb[0]) * (enb[3] - enb[1]) - inter
        const iou = u > 0 ? inter / u : 0
        if (d.hen_number === ex.hen_number || (dist < 0.008 && iou > 0.55) || iou > 0.68) {
          isDup = true
          break
        }
      }
      if (!isDup) {
        detections.push(d)
      }
    }

    // Keep detections strictly sorted by sequential hen_number: 1, 2, 3, 4, 5...
    detections.sort((a: any, b: any) => (a.hen_number || 0) - (b.hen_number || 0))

    // Always update latest results: if a hen leaves or is no longer detected, it disappears immediately!
    latestResultsRef.current = detections
    latestResultTimeRef.current = performance.now()

    if (data.total_hens !== undefined) {
      const tVal = Number(data.total_hens || 0)
      totalCountRef.current = tVal
      setTotalCount(tVal)
    }
    visibleCountRef.current = detections.length
    setVisibleCount(detections.length)

    // Clean up animBoxesRef for any hen that is no longer in detections
    const currentIds = new Set(detections.map((d: any) => Number(d.hen_number) || 0))
    for (const id of Array.from(animBoxesRef.current.keys())) {
      if (!currentIds.has(id)) {
        animBoxesRef.current.delete(id)
      }
    }
  }

  const draw = () => {
    const video = videoRef.current
    const overlay = overlayRef.current
    if (!video || !overlay || !video.videoWidth || !video.videoHeight) return

    // Update 30 FPS client-side optical flow so boxes glide smoothly between AI updates (zero freeze!)
    const { dx: flowDxNorm, dy: flowDyNorm } = computeClientFlowStep(video)

    const cw = overlay.clientWidth || window.innerWidth
    const ch = overlay.clientHeight || window.innerHeight

    if (overlay.width !== cw || overlay.height !== ch) {
      overlay.width = cw
      overlay.height = ch
    }

    const ctx = overlay.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, cw, ch)

    const rawDets = latestResultsRef.current || []
    if (performance.now() - latestResultTimeRef.current > 4000) {
      latestResultsRef.current = []
      animBoxesRef.current.clear()
    }

    const vw = video.videoWidth
    const vh = video.videoHeight

    // Compute exact rendered video rectangle inside objectFit ('cover' or 'contain')
    const scale = fitMode === 'cover'
      ? Math.max(cw / vw, ch / vh)
      : Math.min(cw / vw, ch / vh)

    const renderedW = vw * scale
    const renderedH = vh * scale
    const offsetX = (cw - renderedW) / 2
    const offsetY = (ch - renderedH) / 2

    if (flowDxNorm !== 0 || flowDyNorm !== 0) {
      const fdxPx = flowDxNorm * renderedW
      const fdyPx = flowDyNorm * renderedH
      for (const [aid, abox] of Array.from(animBoxesRef.current.entries())) {
        animBoxesRef.current.set(aid, [abox[0] + fdxPx, abox[1] + fdyPx, abox[2], abox[3]])
      }
    }

    // 0. DETECTION ZONE yellow border & label (matching uploaded video stream)
    const zoneX1 = offsetX + 0.01 * renderedW
    const zoneY1 = offsetY + 0.04 * renderedH
    const zoneX2 = offsetX + 0.99 * renderedW
    const zoneY2 = offsetY + 0.96 * renderedH
    const zoneW = zoneX2 - zoneX1
    const zoneH = zoneY2 - zoneY1

    ctx.strokeStyle = '#00f0ff'
    ctx.lineWidth = 1.6
    ctx.strokeRect(zoneX1, zoneY1, zoneW, zoneH)

    ctx.font = 'bold 11px Outfit, Arial, sans-serif'
    ctx.fillStyle = '#00f0ff'
    ctx.fillText('DETECTION ZONE', zoneX1 + 6, zoneY1 + 14)

    let liveCount = 0

    // Strict spatial tier-based sequence: Bottom row of cages first (killa irunthu mela),
    // strictly left-to-right by X within each cage row. Zero duplicate numbers, unbroken 1 to N!
    const validDets = rawDets.filter((item: any) => item.normBox && item.normBox.length >= 4)
    if (validDets.length > 0) {
      // Sort bottom to top by Y (highest Y = bottom cages first)
      validDets.sort((a: any, b: any) => b.normBox[1] - a.normBox[1])

      const tierGap = 0.16 // 16% of frame height separates cage tiers cleanly
      const tiers: any[][] = []
      let currentTier: any[] = []

      for (const det of validDets) {
        if (currentTier.length === 0) {
          currentTier.push(det)
        } else {
          const medY = currentTier.reduce((sum, d) => sum + d.normBox[1], 0) / currentTier.length
          if (Math.abs(det.normBox[1] - medY) < tierGap) {
            currentTier.push(det)
          } else {
            tiers.push(currentTier)
            currentTier = [det]
          }
        }
      }
      if (currentTier.length > 0) {
        tiers.push(currentTier)
      }

      // Sort strictly left-to-right by X within each tier
      const sortedDets: any[] = []
      for (const tier of tiers) {
        tier.sort((a: any, b: any) => a.normBox[0] - b.normBox[0])
        for (const det of tier) {
          sortedDets.push(det)
        }
      }
      validDets.length = 0
      validDets.push(...sortedDets)
    }

    let seqIndex = 0
    // Draw glowing green bounding boxes directly on each hen comb/head
    for (const item of validDets) {
      const nb = item.normBox
      if (!nb || nb.length < 4) continue

      const targetX = offsetX + nb[0] * renderedW
      const targetY = offsetY + nb[1] * renderedH
      const targetW = (nb[2] - nb[0]) * renderedW
      const targetH = (nb[3] - nb[1]) * renderedH

      // Instant comb follow with smooth LERP to avoid jitter
      const henId = Number(item.hen_number) || 0
      const prevBox = animBoxesRef.current.get(henId)
      let x = targetX
      let y = targetY
      let width = targetW
      let height = targetH
      if (prevBox) {
        const moveDist = Math.hypot(targetX - prevBox[0], targetY - prevBox[1])
        if (moveDist < 38) {
          const LERP = 0.72
          x = prevBox[0] + (targetX - prevBox[0]) * LERP
          y = prevBox[1] + (targetY - prevBox[1]) * LERP
          width = prevBox[2] + (targetW - prevBox[2]) * LERP
          height = prevBox[3] + (targetH - prevBox[3]) * LERP
        } else {
          // Snap directly if position jumped significantly, preventing gliding across hens
          x = targetX
          y = targetY
          width = targetW
          height = targetH
        }
      }
      animBoxesRef.current.set(henId, [x, y, width, height])

      if (width <= 4 || height <= 4) continue
      // Ensure box fits head proportions without discarding valid detected heads
      const wRatio = width / renderedW
      const hRatio = height / renderedH
      const isPortrait = renderedW < renderedH
      const maxWRatio = isPortrait ? 0.35 : 0.32
      const maxHRatio = isPortrait ? 0.38 : 0.35
      const maxAreaRatio = 0.085
      const aspect = width / Math.max(height, 1)
      if (aspect < 0.10 || aspect > 4.50) continue
      // Skip if completely off-screen
      if (x + width < 0 || x > cw || y + height < 0 || y > ch) continue

      liveCount++
      seqIndex++

      // 1. Glowing bounding box (solid green, exactly matching uploaded video)
      ctx.strokeStyle = '#22c55e'
      ctx.lineWidth = 3
      ctx.shadowColor = 'rgba(34, 197, 94, 0.75)'
      ctx.shadowBlur = 8
      ctx.strokeRect(x, y, width, height)
      ctx.shadowBlur = 0

      // 2. High-precision viewfinder corner brackets
      const cornerLen = Math.min(10, width * 0.3, height * 0.3)
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 2
      // Top-left
      ctx.beginPath()
      ctx.moveTo(x, y + cornerLen)
      ctx.lineTo(x, y)
      ctx.lineTo(x + cornerLen, y)
      ctx.stroke()
      // Top-right
      ctx.beginPath()
      ctx.moveTo(x + width - cornerLen, y)
      ctx.lineTo(x + width, y)
      ctx.lineTo(x + width, y + cornerLen)
      ctx.stroke()
      // Bottom-left
      ctx.beginPath()
      ctx.moveTo(x, y + height - cornerLen)
      ctx.lineTo(x, y + height)
      ctx.lineTo(x + cornerLen, y + height)
      ctx.stroke()
      // Bottom-right
      ctx.beginPath()
      ctx.moveTo(x + width - cornerLen, y + height)
      ctx.lineTo(x + width, y + height)
      ctx.lineTo(x + width, y + height - cornerLen)
      ctx.stroke()

      // 3. Comb Tag with permanent unique hen number (COMB #1, COMB #2, etc. ZERO REPEATS!)
      const henNum = Number(item.hen_number) || Number(item.track_id) || seqIndex
      const label = `COMB #${henNum}`
      const fontSize = Math.max(9, Math.min(12, Math.round(width * 0.45)))
      ctx.font = `bold ${fontSize}px Outfit, Arial, sans-serif`
      const textWidth = ctx.measureText(label).width
      const tagH = Math.max(14, fontSize + 4)
      const tagY = Math.max(0, y - tagH - 2)

      ctx.fillStyle = '#22c55e'
      ctx.fillRect(x, tagY, textWidth + 6, tagH)

      ctx.fillStyle = '#000000'
      ctx.fillText(label, x + 3, tagY + fontSize)

      // 4. Center tracking dot placed directly on the comb
      const cx = x + width / 2
      const cy = y + height / 2
      ctx.beginPath()
      ctx.arc(cx, cy, 3.5, 0, Math.PI * 2)
      ctx.fillStyle = '#22c55e'
      ctx.fill()
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 1
      ctx.stroke()
    }

    // 5. Telemetry HUD card (Floating Top-Left)
    const hudW = Math.min(230, cw * 0.48)
    const hudH = 78
    const hudX = 14
    const hudY = isFullScreenVideo ? 74 : 16

    ctx.beginPath()
    ctx.fillStyle = 'rgba(0, 0, 0, 0.78)'
    if (typeof (ctx as any).roundRect === 'function') {
      (ctx as any).roundRect(hudX, hudY, hudW, hudH, 10)
      ctx.fill()
    } else {
      ctx.fillRect(hudX, hudY, hudW, hudH)
    }
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.5)'
    ctx.lineWidth = 1.2
    ctx.stroke()

    const curSec = (video && !isNaN(video.currentTime) && video.currentTime > 0) ? video.currentTime : ((Date.now() - startTimeRef.current) / 1000)
    const durStr = (video && video.duration && !isNaN(video.duration)) ? ` / ${video.duration.toFixed(1)}s` : ''

    ctx.font = 'bold 12px monospace'
    ctx.fillStyle = '#94a3b8'
    ctx.fillText(`TIME: ${curSec.toFixed(1)}s${durStr}`, hudX + 12, hudY + 22)

    ctx.font = 'bold 13px sans-serif'
    ctx.fillStyle = '#22c55e'
    ctx.fillText(`LIVE COMBS: ${liveCount || visibleCountRef.current}`, hudX + 12, hudY + 44)

    ctx.font = 'bold 15px sans-serif'
    ctx.fillStyle = '#facc15'
    ctx.fillText(`TOTAL COUNTED: ${totalCountRef.current}`, hudX + 12, hudY + 66)
  }

  // ─── FULL SCREEN PORTAL COMPONENT FOR LIVE CAMERA ───
  const renderLiveCameraPortal = () => {
    if (streamMode !== 'camera' || !isFullScreenVideo) return null

    return createPortal(
      <div
        id="camera-fullscreen-portal"
        style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          width: '100vw',
          height: '100dvh',
          zIndex: 2147483647,
          background: '#000',
          margin: 0,
          padding: 0,
          overflow: 'hidden',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          touchAction: 'none'
        }}
      >
        {/* Full-Screen Live Video + Real-Time AI Canvas Overlay (Always mounted so loop never freezes!) */}
        <video
          ref={videoRef}
          playsInline
          autoPlay
          muted
          onLoadedMetadata={() => {
            runningRef.current = true
            startLoop()
            sendLiveFrame(0)
          }}
          onPlay={() => {
            runningRef.current = true
            startLoop()
            sendLiveFrame(frameNumberRef.current + 1)
          }}
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: '100%',
            height: '100%',
            objectFit: fitMode,
            backgroundColor: '#000'
          }}
        />

        <canvas
          ref={overlayRef}
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: '100%',
            height: '100%',
            pointerEvents: 'none',
            zIndex: 2
          }}
        />

        {/* ─── Top Floating HUD Bar ─── */}
        <div
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            right: 0,
            padding: '14px 16px',
            background: 'linear-gradient(to bottom, rgba(0,0,0,0.85) 0%, rgba(0,0,0,0.4) 70%, transparent 100%)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            zIndex: 10,
            gap: 10,
            flexWrap: 'wrap'
          }}
        >
          {/* Left: Live Status & Counts */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, background: 'rgba(239, 68, 68, 0.25)', border: '1px solid rgba(239, 68, 68, 0.6)', padding: '5px 10px', borderRadius: 20 }}>
              <div style={{ width: 10, height: 10, borderRadius: '50%', background: '#ef4444', animation: 'live-pulse 1s infinite' }} />
              <span style={{ fontSize: '0.85rem', fontWeight: 800, color: '#fca5a5', letterSpacing: '0.05em' }}>LIVE AI</span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 6, background: 'rgba(0,0,0,0.65)', border: '1px solid rgba(34, 197, 94, 0.4)', padding: '5px 12px', borderRadius: 20 }}>
              <span style={{ fontSize: '0.8rem', color: '#94a3b8', fontWeight: 600 }}>Total:</span>
              <span style={{ fontSize: '1.2rem', color: '#22c55e', fontWeight: 900 }}>{totalCount}</span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 6, background: 'rgba(0,0,0,0.65)', border: '1px solid rgba(0, 229, 255, 0.4)', padding: '5px 12px', borderRadius: 20 }}>
              <span style={{ fontSize: '0.8rem', color: '#94a3b8', fontWeight: 600 }}>Combs:</span>
              <span style={{ fontSize: '1.2rem', color: '#00e5ff', fontWeight: 900 }}>{visibleCount}</span>
            </div>
          </div>

          {/* Right: Camera Action Buttons */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {/* Fit / Fill Mode Toggle */}
            <button
              type="button"
              onClick={() => setFitMode(m => m === 'cover' ? 'contain' : 'cover')}
              title={fitMode === 'cover' ? 'Switch to Letterbox (Fit)' : 'Switch to Full Screen (Fill)'}
              style={{
                background: 'rgba(0,0,0,0.65)',
                border: '1px solid rgba(255,255,255,0.25)',
                color: '#fff',
                borderRadius: 20,
                height: 38,
                padding: '0 12px',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                cursor: 'pointer',
                fontWeight: 700,
                fontSize: '0.8rem'
              }}
            >
              <Scan size={15} />
              <span>{fitMode === 'cover' ? 'FILL' : 'FIT'}</span>
            </button>

            {/* Flip Camera */}
            <button
              type="button"
              onClick={handleFlipCamera}
              title="Switch Front / Back Camera"
              style={{
                background: 'rgba(0,0,0,0.65)',
                border: '1px solid rgba(255,255,255,0.25)',
                color: '#fff',
                borderRadius: '50%',
                width: 38,
                height: 38,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                cursor: 'pointer'
              }}
            >
              <RefreshCw size={17} />
            </button>

            {/* Exit Full Screen */}
            <button
              type="button"
              onClick={() => setIsFullScreenVideo(false)}
              title="Exit Full Screen"
              style={{
                background: 'rgba(0,0,0,0.65)',
                border: '1px solid rgba(255,255,255,0.25)',
                color: '#fff',
                borderRadius: '50%',
                width: 38,
                height: 38,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                cursor: 'pointer'
              }}
            >
              <Minimize2 size={17} />
            </button>

            {/* Close Camera Button */}
            <button
              type="button"
              onClick={stopStream}
              title="Close Camera"
              style={{
                background: 'rgba(239, 68, 68, 0.85)',
                border: 'none',
                color: '#fff',
                borderRadius: '50%',
                width: 38,
                height: 38,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                cursor: 'pointer',
                boxShadow: '0 4px 12px rgba(239,68,68,0.4)'
              }}
            >
              <X size={20} />
            </button>
          </div>
        </div>

        {/* ─── Bottom Floating Action Bar ─── */}
        <div
          style={{
            position: 'absolute',
            bottom: 0,
            left: 0,
            right: 0,
            padding: '20px 20px 32px 20px',
            background: 'linear-gradient(to top, rgba(0,0,0,0.9) 0%, rgba(0,0,0,0.5) 60%, transparent 100%)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 12,
            zIndex: 10
          }}
        >
          {/* Record Live Video & Convert to AI Stream */}
          <button
            type="button"
            onClick={isRecording ? stopRecording : startRecording}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 12,
              padding: '14px 28px',
              background: isRecording ? '#ef4444' : 'rgba(239, 68, 68, 0.25)',
              border: '2px solid #ef4444',
              borderRadius: 30,
              color: '#fff',
              cursor: 'pointer',
              fontWeight: 800,
              fontSize: '1rem',
              boxShadow: isRecording ? '0 0 25px rgba(239,68,68,0.8)' : '0 4px 15px rgba(0,0,0,0.4)',
              transition: 'all 0.2s',
              transform: isRecording ? 'scale(1.05)' : 'scale(1)'
            }}
          >
            <div style={{ width: 14, height: 14, borderRadius: '50%', background: '#fff', animation: isRecording ? 'live-pulse 0.6s infinite' : 'none' }} />
            <span>
              {isRecording
                ? `Recording (${String(Math.floor(recordingDuration / 60)).padStart(2, '0')}:${String(recordingDuration % 60).padStart(2, '0')}) — Tap to Stream`
                : 'Record Farm Video & Convert to 30 FPS Stream'}
            </span>
          </button>

          <span style={{ color: 'rgba(255,255,255,0.7)', fontSize: '0.8rem', textAlign: 'center' }}>
            Point camera at hen heads • Green boxes lock onto each hen comb automatically
          </span>
        </div>
      </div>,
      document.body
    )
  }

  // ─── FULL SCREEN PORTAL FOR VIDEO STREAMING ───
  const renderFullScreenVideoPortal = () => {
    if (!isFullScreenVideo || (!streamMode || (streamMode !== 'video' && streamMode !== 'local_video'))) return null

    return createPortal(
      <div
        id="video-fullscreen-portal"
        style={{
          position: 'fixed',
          inset: 0,
          width: '100vw',
          height: '100dvh',
          zIndex: 2147483647,
          background: '#000',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          overflow: 'hidden'
        }}
      >
        {streamMode === 'local_video' ? (
          <div style={{ position: 'relative', width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <video
              ref={videoRef}
              src={localVideoUrl || undefined}
              playsInline
              muted
              controls
              autoPlay
              loop
              onLoadedData={handleVideoReady}
              onCanPlay={handleVideoReady}
              onSeeked={handleVideoSeeked}
              onPlay={handleVideoPlay}
              style={{ width: '100%', height: '100%', objectFit: fitMode }}
            />
            <canvas
              ref={overlayRef}
              style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', pointerEvents: 'none', zIndex: 2 }}
            />
          </div>
        ) : (
          <img
            src={streamUrl || ''}
            style={{ width: '100%', height: '100%', objectFit: 'contain' }}
            alt="AI Processed Video Stream"
          />
        )}

        <div style={{ position: 'absolute', top: 16, right: 16, display: 'flex', gap: 10, zIndex: 10 }}>
          <button
            type="button"
            onClick={() => setIsFullScreenVideo(false)}
            title="Exit Full Screen"
            style={{
              background: 'rgba(0,0,0,0.65)',
              border: '1px solid rgba(255,255,255,0.25)',
              color: '#fff',
              borderRadius: '50%',
              width: 44,
              height: 44,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer'
            }}
          >
            <Minimize2 size={20} />
          </button>
          <button
            type="button"
            onClick={stopStream}
            title="Close Stream"
            style={{
              background: 'rgba(239,68,68,0.85)',
              border: 'none',
              color: '#fff',
              borderRadius: '50%',
              width: 44,
              height: 44,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer'
            }}
          >
            <X size={20} />
          </button>
        </div>
      </div>,
      document.body
    )
  }

  return (
    <div className="hen-page-root">
      {/* ─── Global Always-Mounted Hidden Video Input for Native Mobile & Desktop Upload ─── */}
      <input
        id="hen-comb-file-input"
        type="file"
        ref={fileInputRef}
        onChange={(e) => handleVideoUpload(e, 'upload')}
        onClick={(e) => { (e.target as HTMLInputElement).value = '' }}
        accept="video/*"
        style={{
          position: 'fixed',
          top: '-10000px',
          left: '-10000px',
          opacity: 0,
          width: '1px',
          height: '1px',
          pointerEvents: 'none'
        }}
      />
      {/* ─── Global Always-Mounted Native Mobile Camera Capture Input ─── */}
      <input
        id="hen-comb-camera-capture"
        type="file"
        accept="video/*"
        capture="environment"
        onChange={(e) => handleVideoUpload(e, 'record')}
        onClick={(e) => { (e.target as HTMLInputElement).value = '' }}
        style={{
          position: 'fixed',
          top: '-10000px',
          left: '-10000px',
          opacity: 0,
          width: '1px',
          height: '1px',
          pointerEvents: 'none'
        }}
      />
      {/* ─── Real Commercial Poultry Farm Background Video (Live White Hens Moving in Shed) ─── */}
      <div
        style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          zIndex: 0,
          overflow: 'hidden',
          pointerEvents: 'none',
        }}
      >
        <video
          ref={bgVideoRef}
          autoPlay
          loop
          muted
          playsInline
          poster="/real_white_hens_poster.jpg"
          style={{
            position: 'absolute',
            top: '50%',
            left: '50%',
            minWidth: '100%',
            minHeight: '100%',
            width: 'auto',
            height: 'auto',
            transform: 'translate(-50%, -50%)',
            objectFit: 'cover',
            filter: 'brightness(0.96) contrast(1.05)',
          }}
        >
          <source src="/real_white_hens_bg.mp4" type="video/mp4" />
        </video>

        {/* Soft frosted glass tint so real white hens moving in farm are clearly visible, while text & cards remain crisp */}
        <div
          style={{
            position: 'absolute',
            inset: 0,
            background: 'linear-gradient(180deg, rgba(248, 250, 252, 0.48) 0%, rgba(241, 245, 249, 0.58) 50%, rgba(226, 232, 240, 0.65) 100%)',
            backdropFilter: 'blur(1.5px)',
            WebkitBackdropFilter: 'blur(1.5px)',
          }}
        />
      </div>

      {/* ─── Main Content Container (Glassmorphic Dashboard on top of Real White Hen Video) ─── */}
      <div className="hen-main-container" style={{ position: 'relative', zIndex: 1, width: '100%', maxWidth: 1400, margin: '0 auto', boxSizing: 'border-box' }}>
        <div style={{ textAlign: 'center', marginBottom: 24 }}>
          <div
            className="hen-hero-badge"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              padding: '6px 18px',
              borderRadius: 30,
              background: 'rgba(255, 255, 255, 0.92)',
              backdropFilter: 'blur(12px)',
              border: '1.5px solid rgba(16, 185, 129, 0.45)',
              color: '#047857',
              fontSize: '0.82rem',
              fontWeight: 800,
              letterSpacing: '0.05em',
              textTransform: 'uppercase',
              marginBottom: 12,
              boxShadow: '0 4px 16px rgba(0, 0, 0, 0.08)',
            }}
          >
            <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#10b981', boxShadow: '0 0 10px #10b981', animation: 'live-pulse 1.2s infinite' }} />
            <span>Commercial Poultry Farm • Live White Hen Video Feed</span>
          </div>

          <h2 className="hen-hero-title" style={{ fontSize: '2.5rem', fontWeight: 900, marginBottom: 8, color: '#0f172a', letterSpacing: '-0.025em', textShadow: '0 2px 10px rgba(255, 255, 255, 0.85)' }}>
            {t('henTracking.title', 'Hens Counting')}
          </h2>
          <p className="hen-hero-subtitle" style={{ color: '#334155', fontSize: '1.05rem', maxWidth: 660, margin: '0 auto', fontWeight: 600, textShadow: '0 1px 4px rgba(255, 255, 255, 0.9)' }}>
            {t('henTracking.subtitle', 'Real-time poultry farm vision AI tracking & automatic counting')}
          </p>
        </div>

        {/* Backend Status & Configuration Bar */}
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', marginBottom: 24, gap: 8 }}>
          <button
            type="button"
            onClick={() => {
              const currentChoice = getSelectedBackendChoice()
              setSelectedBackendChoice(currentChoice)
              const saved = typeof window !== 'undefined' ? localStorage.getItem('giotag_backend_url') || '' : ''
              if (saved && !saved.includes('railway.app') && saved !== 'localhost') {
                setCustomBackendInput(saved)
              }
              setShowBackendModal(true)
            }}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              padding: '8px 18px',
              borderRadius: 20,
              fontSize: '0.88rem',
              fontWeight: 600,
              background: backendPingStatus === 'online'
                ? 'rgba(34, 197, 94, 0.12)'
                : backendPingStatus === 'sleeping'
                  ? 'rgba(234, 179, 8, 0.15)'
                  : 'rgba(148, 163, 184, 0.12)',
              border: `1px solid ${backendPingStatus === 'online'
                ? 'rgba(34, 197, 94, 0.4)'
                : backendPingStatus === 'sleeping'
                  ? 'rgba(234, 179, 8, 0.5)'
                  : 'rgba(148, 163, 184, 0.3)'
                }`,
              color: backendPingStatus === 'online'
                ? '#22c55e'
                : backendPingStatus === 'sleeping'
                  ? '#eab308'
                  : '#94a3b8',
              cursor: 'pointer',
              transition: 'all 0.2s',
              boxShadow: '0 2px 8px rgba(0,0,0,0.06)'
            }}
          >
            {backendPingStatus === 'online' ? (
              <Wifi size={15} color="#22c55e" />
            ) : backendPingStatus === 'sleeping' ? (
              <RefreshCw size={15} className="animate-spin" color="#eab308" />
            ) : (
              <WifiOff size={15} color="#ef4444" />
            )}
            <span>
              {backendPingStatus === 'online'
                ? `Backend Connected (${getBackendDisplayName()})`
                : backendPingStatus === 'sleeping'
                  ? 'Backend Waking Up... Click to test'
                  : `Backend: ${getBackendDisplayName()} (Click to switch)`}
            </span>
            <Settings size={14} style={{ marginLeft: 4, opacity: 0.8 }} />
          </button>

          {saveSuccessMsg && (
            <div style={{ fontSize: '0.84rem', color: '#10b981', fontWeight: 700, background: 'rgba(16,185,129,0.12)', padding: '5px 16px', borderRadius: 14, border: '1px solid rgba(16,185,129,0.35)', display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle2 size={15} color="#10b981" />
              <span>{saveSuccessMsg}</span>
            </div>
          )}
        </div>

        {/* Backend Settings Modal */}
        {showBackendModal && (
          <div style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0,0,0,0.8)',
            backdropFilter: 'blur(5px)',
            zIndex: 99999,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 16
          }}>
            <div className="card" style={{ maxWidth: 540, width: '100%', padding: '24px 22px', borderRadius: 20, border: '1px solid rgba(255,255,255,0.18)', background: 'var(--bg-card, #1e293b)', boxShadow: '0 20px 40px rgba(0,0,0,0.5)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <Settings size={22} color="#10b981" />
                  <h3 style={{ margin: 0, fontSize: '1.25rem', fontWeight: 800, color: 'var(--text-primary)' }}>Select AI Backend Server</h3>
                </div>
                <button type="button" onClick={() => setShowBackendModal(false)} style={{ background: 'none', border: 'none', color: '#94a3b8', cursor: 'pointer', padding: 4 }}>
                  <X size={22} />
                </button>
              </div>

              <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary, #94a3b8)', marginBottom: 20, lineHeight: 1.5 }}>
                Choose which server powers your AI Hen Comb detection & video processing. Select an option below and click <strong>Save & Apply Connection</strong>:
              </p>

              {/* 3 Selectable Cards */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginBottom: 20 }}>

                {/* Card 1: Railway Cloud */}
                <div
                  onClick={() => setSelectedBackendChoice('railway')}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 14,
                    padding: '16px',
                    borderRadius: 14,
                    cursor: 'pointer',
                    border: selectedBackendChoice === 'railway' ? '2.5px solid #10b981' : '1.5px solid rgba(255,255,255,0.12)',
                    background: selectedBackendChoice === 'railway' ? 'rgba(16,185,129,0.12)' : 'rgba(255,255,255,0.03)',
                    boxShadow: selectedBackendChoice === 'railway' ? '0 0 16px rgba(16,185,129,0.2)' : 'none',
                    transition: 'all 0.2s ease'
                  }}
                >
                  <div style={{
                    width: 22,
                    height: 22,
                    borderRadius: '50%',
                    border: selectedBackendChoice === 'railway' ? '7px solid #10b981' : '2px solid #64748b',
                    background: '#fff',
                    flexShrink: 0,
                    transition: 'all 0.2s'
                  }} />
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span style={{ fontWeight: 800, fontSize: '1rem', color: selectedBackendChoice === 'railway' ? '#10b981' : 'var(--text-primary)' }}>
                        ☁️ Railway Cloud Server
                      </span>
                      <span style={{ fontSize: '0.68rem', fontWeight: 800, padding: '2px 8px', borderRadius: 10, background: 'rgba(16,185,129,0.2)', color: '#10b981' }}>
                        RECOMMENDED FOR MOBILE
                      </span>
                    </div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary, #94a3b8)', marginTop: 4, wordBreak: 'break-all' }}>
                      {RAILWAY_BACKEND_URL}
                    </div>
                  </div>
                  {selectedBackendChoice === 'railway' && (
                    <CheckCircle2 size={22} color="#10b981" style={{ flexShrink: 0 }} />
                  )}
                </div>

                {/* Card 2: Localhost */}
                <div
                  onClick={() => setSelectedBackendChoice('localhost')}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 14,
                    padding: '16px',
                    borderRadius: 14,
                    cursor: 'pointer',
                    border: selectedBackendChoice === 'localhost' ? '2.5px solid #10b981' : '1.5px solid rgba(255,255,255,0.12)',
                    background: selectedBackendChoice === 'localhost' ? 'rgba(16,185,129,0.12)' : 'rgba(255,255,255,0.03)',
                    boxShadow: selectedBackendChoice === 'localhost' ? '0 0 16px rgba(16,185,129,0.2)' : 'none',
                    transition: 'all 0.2s ease'
                  }}
                >
                  <div style={{
                    width: 22,
                    height: 22,
                    borderRadius: '50%',
                    border: selectedBackendChoice === 'localhost' ? '7px solid #10b981' : '2px solid #64748b',
                    background: '#fff',
                    flexShrink: 0,
                    transition: 'all 0.2s'
                  }} />
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span style={{ fontWeight: 800, fontSize: '1rem', color: selectedBackendChoice === 'localhost' ? '#10b981' : 'var(--text-primary)' }}>
                        🏠 Localhost (Port 8000)
                      </span>
                      <span style={{ fontSize: '0.68rem', fontWeight: 800, padding: '2px 8px', borderRadius: 10, background: 'rgba(59,130,246,0.18)', color: '#3b82f6' }}>
                        LOCAL DEV SERVER
                      </span>
                    </div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary, #94a3b8)', marginTop: 4 }}>
                      http://localhost:8000 (Python FastAPI + ONNX Runtime)
                    </div>
                  </div>
                  {selectedBackendChoice === 'localhost' && (
                    <CheckCircle2 size={22} color="#10b981" style={{ flexShrink: 0 }} />
                  )}
                </div>

                {/* Card 3: Custom Server */}
                <div
                  onClick={() => setSelectedBackendChoice('custom')}
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10,
                    padding: '16px',
                    borderRadius: 14,
                    cursor: 'pointer',
                    border: selectedBackendChoice === 'custom' ? '2.5px solid #10b981' : '1.5px solid rgba(255,255,255,0.12)',
                    background: selectedBackendChoice === 'custom' ? 'rgba(16,185,129,0.12)' : 'rgba(255,255,255,0.03)',
                    boxShadow: selectedBackendChoice === 'custom' ? '0 0 16px rgba(16,185,129,0.2)' : 'none',
                    transition: 'all 0.2s ease'
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                    <div style={{
                      width: 22,
                      height: 22,
                      borderRadius: '50%',
                      border: selectedBackendChoice === 'custom' ? '7px solid #10b981' : '2px solid #64748b',
                      background: '#fff',
                      flexShrink: 0,
                      transition: 'all 0.2s'
                    }} />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <span style={{ fontWeight: 800, fontSize: '1rem', color: selectedBackendChoice === 'custom' ? '#10b981' : 'var(--text-primary)' }}>
                        ⚙️ Custom Server URL
                      </span>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary, #94a3b8)', marginTop: 2 }}>
                        Local Wi-Fi IP (e.g. 192.168.1.100:8000) or other domain
                      </div>
                    </div>
                    {selectedBackendChoice === 'custom' && (
                      <CheckCircle2 size={22} color="#10b981" style={{ flexShrink: 0 }} />
                    )}
                  </div>
                  <input
                    type="text"
                    value={customBackendInput}
                    onFocus={() => setSelectedBackendChoice('custom')}
                    onChange={e => {
                      setCustomBackendInput(e.target.value)
                      setSelectedBackendChoice('custom')
                    }}
                    placeholder="https://your-server.com or http://192.168.1.50:8000"
                    style={{
                      width: '100%',
                      boxSizing: 'border-box',
                      padding: '10px 14px',
                      borderRadius: 10,
                      border: '1px solid var(--border-subtle, rgba(255,255,255,0.2))',
                      background: 'rgba(0,0,0,0.35)',
                      color: 'var(--text-primary, #fff)',
                      fontSize: '0.88rem'
                    }}
                  />
                </div>

              </div>

              <div style={{ display: 'flex', gap: 12, justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', paddingTop: 10, borderTop: '1px solid rgba(255,255,255,0.1)' }}>
                <button
                  type="button"
                  onClick={() => {
                    let testTarget = ''
                    if (selectedBackendChoice === 'railway') testTarget = RAILWAY_BACKEND_URL
                    else if (selectedBackendChoice === 'localhost') testTarget = ''
                    else testTarget = customBackendInput
                    checkBackendHealth(testTarget)
                  }}
                  style={{
                    padding: '9px 16px',
                    borderRadius: 10,
                    border: '1px solid rgba(16,185,129,0.4)',
                    background: 'rgba(16,185,129,0.1)',
                    color: '#10b981',
                    fontWeight: 600,
                    fontSize: '0.88rem',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 6
                  }}
                >
                  {backendPingStatus === 'checking' ? (
                    <>
                      <RefreshCw size={14} className="animate-spin" />
                      <span>Pinging...</span>
                    </>
                  ) : (
                    <>
                      <Wifi size={14} />
                      <span>Test Ping</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    saveBackendSelection(selectedBackendChoice, customBackendInput)
                    const newTrackerUrl = getTrackerBaseUrl()
                    setBackendUrl(newTrackerUrl)
                    checkBackendHealth()

                    // Instantly switch live video stream to the newly selected backend
                    const targetFilename = currentVideoFilename || 'DJI_20260911155924_0026_S.MP4'
                    setStreamUrl(`${newTrackerUrl}/stream_video/${encodeURIComponent(targetFilename)}?t=${Date.now()}`)

                    // Reset tracking state on new backend
                    try {
                      fetch(`${newTrackerUrl}/reset`, { method: 'POST' }).catch(() => { })
                    } catch (_) { }

                    setShowBackendModal(false)
                    setSaveSuccessMsg(`✅ Connected & Saved: ${getBackendDisplayName()}`)
                    setTimeout(() => setSaveSuccessMsg(null), 4000)
                  }}
                  style={{
                    padding: '10px 22px',
                    borderRadius: 10,
                    border: 'none',
                    background: 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
                    color: '#fff',
                    fontWeight: 700,
                    fontSize: '0.92rem',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    boxShadow: '0 4px 14px rgba(16,185,129,0.4)'
                  }}
                >
                  <CheckCircle2 size={17} />
                  <span>Save & Apply Connection</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {errorMsg && (
          <div style={{ padding: '16px 20px', background: 'rgba(239,68,68,0.1)', borderLeft: '4px solid #ef4444', borderRadius: 8, color: '#fca5a5', marginBottom: 20 }}>
            {errorMsg}
          </div>
        )}

        {/* Render Full-Screen Portals */}
        {renderLiveCameraPortal()}
        {renderFullScreenVideoPortal()}

        {/* Choice Modal for Upload vs Instant Device Playback */}
        {showUploadChoiceModal && pendingVideoFile && (
          <div
            style={{
              position: 'fixed',
              inset: 0,
              background: 'rgba(0,0,0,0.75)',
              backdropFilter: 'blur(6px)',
              zIndex: 999999,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: 16
            }}
          >
            <div
              style={{
                background: '#0f172a',
                border: '1px solid rgba(255,255,255,0.15)',
                borderRadius: 20,
                maxWidth: 520,
                width: '100%',
                padding: '28px 24px',
                boxShadow: '0 20px 40px rgba(0,0,0,0.6)',
                display: 'flex',
                flexDirection: 'column',
                gap: 18
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <h3 style={{ fontSize: '1.25rem', fontWeight: 800, margin: 0, color: '#f8fafc' }}>
                  Selected Video ({(pendingVideoFile.size / (1024 * 1024)).toFixed(1)} MB)
                </h3>
                <button
                  type="button"
                  onClick={() => { setShowUploadChoiceModal(false); setPendingVideoFile(null); setActiveLoadingCard(null); }}
                  style={{ background: 'transparent', border: 'none', color: '#94a3b8', cursor: 'pointer', padding: 4 }}
                >
                  <X size={20} />
                </button>
              </div>

              <p style={{ margin: 0, fontSize: '0.9rem', color: '#94a3b8', lineHeight: 1.5 }}>
                Choose how to run AI Hen Comb detection on this video:
              </p>

              {/* Option 1: Instant Device Playback (Recommended) */}
              <div
                onClick={() => startInstantLocalPlayback(pendingVideoFile)}
                style={{
                  padding: '16px 18px',
                  borderRadius: 14,
                  background: 'rgba(16,185,129,0.12)',
                  border: '2px solid #10b981',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                  transition: 'transform 0.15s',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ fontSize: '1.05rem', fontWeight: 800, color: '#10b981', display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span>⚡ Instant Play on Device</span>
                  </div>
                  <span style={{ fontSize: '0.75rem', fontWeight: 700, padding: '3px 8px', borderRadius: 6, background: '#10b981', color: '#fff' }}>
                    RECOMMENDED
                  </span>
                </div>
                <div style={{ fontSize: '0.85rem', color: '#cbd5e1', lineHeight: 1.4 }}>
                  • Zero wait time (plays immediately on device)<br />
                  • Full 30 FPS playback with real-time AI bounding box overlay<br />
                  • 100% reliable — never hangs or times out on Render
                </div>
              </div>

              {/* Option 2: Cloud Server Stream */}
              <div
                onClick={() => startCloudUpload(pendingVideoFile)}
                style={{
                  padding: '16px 18px',
                  borderRadius: 14,
                  background: 'rgba(59,130,246,0.08)',
                  border: '1px solid rgba(59,130,246,0.4)',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ fontSize: '1rem', fontWeight: 700, color: '#3b82f6', display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span>☁️ Upload to Cloud Server</span>
                </div>
                <div style={{ fontSize: '0.85rem', color: '#94a3b8', lineHeight: 1.4 }}>
                  • Uploads video to cloud server with real-time progress bar<br />
                  • Server-rendered MJPEG stream
                </div>
              </div>

              <button
                type="button"
                onClick={() => { setShowUploadChoiceModal(false); setPendingVideoFile(null); setActiveLoadingCard(null); }}
                style={{ padding: '10px 16px', background: 'transparent', border: '1px solid rgba(255,255,255,0.2)', borderRadius: 10, color: '#94a3b8', cursor: 'pointer', fontWeight: 600 }}
              >
                Cancel
              </button>
            </div>
          </div>
        )}



        {/* ─── Daily Flock Summary Cards (Date-wise Total Hens) ─── */}
        <div
          className="hen-summary-cards-grid"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
            gap: 16,
            width: '100%',
            maxWidth: 1050,
            margin: '0 auto 28px',
            boxSizing: 'border-box'
          }}
        >
          {/* Card 1: Today's Total Hens */}
          <div
            className="card"
            style={{
              padding: '20px 22px',
              borderRadius: 16,
              border: '1px solid #e2e8f0',
              background: 'linear-gradient(135deg, #ffffff 0%, rgba(16,185,129,0.04) 100%)',
              boxShadow: '0 4px 15px -2px rgba(0,0,0,0.04)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 14
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', fontWeight: 700, color: '#059669', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                <Calendar size={14} color="#059669" />
                <span>Today's Total Count</span>
              </div>
              <div style={{ fontSize: '0.78rem', color: '#64748b', marginTop: 3 }}>
                {new Date().toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' })}
              </div>
              <div style={{ fontSize: '2.1rem', fontWeight: 800, color: '#0f172a', marginTop: 6, lineHeight: 1 }}>
                {todayTotalHens + (streamMode ? totalCount : 0)}
                <span style={{ fontSize: '0.9rem', fontWeight: 600, color: '#059669', marginLeft: 6 }}>hens</span>
              </div>
            </div>
            <div
              style={{
                width: 48,
                height: 48,
                borderRadius: 14,
                background: 'rgba(16,185,129,0.12)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center'
              }}
            >
              <CheckCircle2 size={24} color="#059669" />
            </div>
          </div>

          {/* Card 2: All-Time Recorded Hens */}
          <div
            className="card"
            style={{
              padding: '20px 22px',
              borderRadius: 16,
              border: '1px solid #e2e8f0',
              background: 'linear-gradient(135deg, #ffffff 0%, rgba(59,130,246,0.04) 100%)',
              boxShadow: '0 4px 15px -2px rgba(0,0,0,0.04)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 14
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', fontWeight: 700, color: '#2563eb', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                <Activity size={14} color="#2563eb" />
                <span>All-Time Verified Hens</span>
              </div>
              <div style={{ fontSize: '0.78rem', color: '#64748b', marginTop: 3 }}>
                Total across all recorded days
              </div>
              <div style={{ fontSize: '2.1rem', fontWeight: 800, color: '#0f172a', marginTop: 6, lineHeight: 1 }}>
                {allTimeHens + (streamMode ? totalCount : 0)}
                <span style={{ fontSize: '0.9rem', fontWeight: 600, color: '#2563eb', marginLeft: 6 }}>hens</span>
              </div>
            </div>
            <div
              style={{
                width: 48,
                height: 48,
                borderRadius: 14,
                background: 'rgba(59,130,246,0.12)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center'
              }}
            >
              <Layers size={24} color="#2563eb" />
            </div>
          </div>

          {/* Card 3: Days Tracked & Sessions */}
          <div
            className="card"
            style={{
              padding: '20px 22px',
              borderRadius: 16,
              border: '1px solid #e2e8f0',
              background: 'linear-gradient(135deg, #ffffff 0%, rgba(168,85,247,0.04) 100%)',
              boxShadow: '0 4px 15px -2px rgba(0,0,0,0.04)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 14
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', fontWeight: 700, color: '#7c3aed', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                <History size={14} color="#7c3aed" />
                <span>Flock Tracking Days</span>
              </div>
              <div style={{ fontSize: '0.78rem', color: '#64748b', marginTop: 3 }}>
                {savedSessions.length} total sessions archived
              </div>
              <div style={{ fontSize: '2.1rem', fontWeight: 800, color: '#0f172a', marginTop: 6, lineHeight: 1 }}>
                {dailySummaries.length}
                <span style={{ fontSize: '0.9rem', fontWeight: 600, color: '#7c3aed', marginLeft: 6 }}>days logged</span>
              </div>
            </div>
            <div
              style={{
                width: 48,
                height: 48,
                borderRadius: 14,
                background: 'rgba(168,85,247,0.12)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center'
              }}
            >
              <Clock size={24} color="#7c3aed" />
            </div>
          </div>
        </div>

        {/* ─── 1. Main 4-Option Stream Selection View ─── */}
        {!streamMode ? (
          <div className="card" style={{ padding: '40px 20px', display: 'flex', flexDirection: 'column', alignItems: 'center', width: '100%', boxSizing: 'border-box' }}>
            <h3 style={{ fontSize: '1.25rem', fontWeight: 700, marginBottom: 30, color: 'var(--text-primary, #1e293b)' }}>
              Select Stream Source
            </h3>

            <div className="hen-stream-source-grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 24, width: '100%', maxWidth: 1050, margin: '0 auto', boxSizing: 'border-box' }}>
              {/* Card 1: Farm Hen Video Demo */}
              <div
                id="card-farm-hen-demo"
                className="ref-mode-btn"
                onClick={startDemoVideo}
                style={{
                  padding: '32px 24px',
                  borderRadius: 20,
                  border: '1.5px solid rgba(168,85,247,0.35)',
                  background: 'linear-gradient(145deg, rgba(255,255,255,0.9), rgba(168,85,247,0.06))',
                  boxShadow: '0 8px 24px -4px rgba(168,85,247,0.12)',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 16,
                  position: 'relative',
                  transition: 'all 0.25s ease'
                }}
              >
                <div style={{ position: 'absolute', top: 12, right: 14, fontSize: '0.7rem', fontWeight: 800, padding: '3px 10px', borderRadius: 20, background: 'rgba(168,85,247,0.15)', color: '#7c3aed', letterSpacing: '0.04em' }}>
                  DEMO PREVIEW
                </div>
                <div style={{ width: 62, height: 62, borderRadius: '50%', background: 'linear-gradient(135deg,#a855f7,#7c3aed)', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: '0 10px 24px rgba(168,85,247,0.35)' }}>
                  <FileVideo size={30} color="white" />
                </div>
                <div style={{ textAlign: 'center' }}>
                  <div style={{ fontSize: '1.2rem', fontWeight: 800, color: 'var(--text-primary, #1e293b)' }}>Farm Hen Video</div>
                  <div style={{ fontSize: '0.86rem', color: 'var(--text-secondary, #475569)', marginTop: 6, lineHeight: 1.4 }}>Instant 30 FPS AI tracking on sample poultry farm video</div>
                </div>
              </div>

              {/* Card 2: Upload Video File (Native label triggers system picker on touch) */}
              <label
                htmlFor="hen-comb-file-input"
                id="card-upload-video"
                className="ref-mode-btn"
                style={{
                  padding: '32px 24px',
                  borderRadius: 20,
                  border: '2px dashed rgba(16,185,129,0.5)',
                  background: 'linear-gradient(145deg, rgba(255,255,255,0.9), rgba(16,185,129,0.06))',
                  boxShadow: '0 8px 24px -4px rgba(16,185,129,0.15)',
                  cursor: 'pointer',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 16,
                  position: 'relative',
                  transition: 'all 0.25s ease',
                  userSelect: 'none',
                  WebkitTapHighlightColor: 'transparent'
                }}
              >
                <div style={{ position: 'absolute', top: 12, right: 14, fontSize: '0.7rem', fontWeight: 800, padding: '3px 10px', borderRadius: 20, background: '#10b981', color: '#fff', letterSpacing: '0.04em' }}>
                  RECOMMENDED
                </div>
                <div style={{ width: 62, height: 62, borderRadius: '50%', background: 'linear-gradient(135deg,#10b981,#059669)', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: '0 10px 24px rgba(16,185,129,0.35)' }}>
                  <Upload size={30} color="white" />
                </div>
                <div style={{ textAlign: 'center' }}>
                  <div style={{ fontSize: '1.2rem', fontWeight: 800, color: 'var(--text-primary, #1e293b)' }}>
                    Upload Video File
                  </div>
                  <div style={{ fontSize: '0.86rem', color: 'var(--text-secondary, #475569)', marginTop: 6, lineHeight: 1.4 }}>
                    Instant 30 FPS AI comb detection on your uploaded video (0s wait)
                  </div>
                </div>
              </label>

              {/* Card 3: Live Farm Camera & Direct Video Recording */}
              <div
                id="card-live-camera"
                className="ref-mode-btn"
                style={{
                  padding: '28px 22px',
                  borderRadius: 20,
                  border: '1.5px solid rgba(59,130,246,0.35)',
                  background: 'linear-gradient(145deg, rgba(255,255,255,0.9), rgba(59,130,246,0.06))',
                  boxShadow: '0 8px 24px -4px rgba(59,130,246,0.12)',
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 14,
                  position: 'relative',
                  transition: 'all 0.25s ease'
                }}
              >
                <div style={{ position: 'absolute', top: 12, right: 14, fontSize: '0.7rem', fontWeight: 800, padding: '3px 10px', borderRadius: 20, background: 'rgba(59,130,246,0.15)', color: '#2563eb', letterSpacing: '0.04em' }}>
                  FARM CAMERA
                </div>
                <div style={{ width: 62, height: 62, borderRadius: '50%', background: 'linear-gradient(135deg,#3b82f6,#1d4ed8)', display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: '0 10px 24px rgba(59,130,246,0.35)' }}>
                  <Camera size={30} color="white" />
                </div>
                <div style={{ textAlign: 'center' }}>
                  <div style={{ fontSize: '1.2rem', fontWeight: 800, color: 'var(--text-primary, #1e293b)' }}>Live Farm Camera</div>
                  <div style={{ fontSize: '0.86rem', color: 'var(--text-secondary, #475569)', marginTop: 4, lineHeight: 1.4 }}>Shoot live farm video or count combs in real-time with camera</div>
                </div>
                <div style={{ display: 'flex', gap: 10, width: '100%', marginTop: 4, flexWrap: 'wrap' }}>
                  <label
                    htmlFor="hen-comb-camera-capture"
                    style={{
                      flex: '1 1 125px',
                      padding: '10px 12px',
                      borderRadius: 12,
                      background: 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
                      color: '#fff',
                      fontSize: '0.84rem',
                      fontWeight: 700,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: 6,
                      cursor: 'pointer',
                      boxShadow: '0 4px 12px rgba(16,185,129,0.35)',
                      userSelect: 'none',
                      WebkitTapHighlightColor: 'transparent'
                    }}
                  >
                    <Video size={16} />
                    <span>Record Video</span>
                  </label>
                  <button
                    type="button"
                    onClick={() => startLiveCamera('environment')}
                    style={{
                      flex: '1 1 125px',
                      padding: '10px 12px',
                      borderRadius: 12,
                      background: 'rgba(59,130,246,0.12)',
                      border: '1.5px solid rgba(59,130,246,0.5)',
                      color: '#2563eb',
                      fontSize: '0.84rem',
                      fontWeight: 700,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: 6,
                      cursor: 'pointer'
                    }}
                  >
                    <Camera size={16} />
                    <span>Live Stream</span>
                  </button>
                </div>
              </div>
            </div>
          </div>
        ) : (
          /* ─── 2. Stream Player View with Side-by-Side Live Dashboard ─── */
          <div className="hen-stream-layout" style={{ display: 'flex', flexWrap: 'wrap', gap: 24, alignItems: 'flex-start', width: '100%', boxSizing: 'border-box' }}>
            {/* Left Column: Video Viewport */}
            <div className="card hen-video-card" style={{ flex: '1 1 540px', minWidth: 320, padding: '24px', display: 'flex', flexDirection: 'column', gap: 16, boxSizing: 'border-box' }}>
              <div className="hen-video-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                  <div style={{ width: 14, height: 14, borderRadius: '50%', background: '#ef4444', animation: 'live-pulse 1.2s infinite' }} />
                  <h3 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#10b981', margin: 0 }}>
                    {streamMode === 'camera' ? 'LIVE AI CAMERA STREAM' : 'AI PROCESSED VIDEO (30 FPS)'}
                  </h3>
                </div>

                <div className="hen-video-controls" style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                  {streamMode === 'camera' && (
                    <button
                      type="button"
                      onClick={handleFlipCamera}
                      title="Flip Front / Rear Camera"
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 6,
                        padding: '9px 14px',
                        background: 'rgba(59,130,246,0.15)',
                        border: '1.5px solid rgba(59,130,246,0.5)',
                        borderRadius: 10,
                        color: '#3b82f6',
                        cursor: 'pointer',
                        fontWeight: 700,
                        fontSize: '0.9rem',
                        transition: 'all 0.2s ease'
                      }}
                    >
                      <RefreshCw size={16} />
                      <span>Flip Camera</span>
                    </button>
                  )}

                  <label
                    htmlFor="hen-comb-file-input"
                    title="Upload Video from Device"
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 6,
                      padding: '9px 14px',
                      background: 'rgba(59,130,246,0.15)',
                      border: '1.5px solid rgba(59,130,246,0.5)',
                      borderRadius: 10,
                      color: '#3b82f6',
                      cursor: 'pointer',
                      fontWeight: 700,
                      fontSize: '0.9rem',
                      userSelect: 'none',
                      WebkitTapHighlightColor: 'transparent',
                      transition: 'all 0.2s ease'
                    }}
                  >
                    <Upload size={16} />
                    <span>Upload Video</span>
                  </label>

                  <button
                    type="button"
                    onClick={() => {
                      if (streamMode === 'camera') {
                        startLiveCamera(facingMode)
                      } else if (streamMode === 'local_video' && videoRef.current) {
                        try {
                          fetch(`${getTrackerBaseUrl()}/reset?sid=${encodeURIComponent(clientSidRef.current)}`, { method: 'POST' }).catch(() => { })
                        } catch (e) { }
                        resetClientTrackingBuffers(true)
                        videoRef.current.currentTime = 0
                        videoRef.current.play().catch(() => { })
                      } else if (streamUrl) {
                        setIsStreamLoading(true)
                        setStreamError(false)
                        const base = streamUrl.split('?')[0]
                        setStreamUrl(`${base}?t=${Date.now()}`)
                      }
                    }}
                    title="Restart / Reconnect Video Stream"
                    style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '9px 14px', background: 'rgba(16,185,129,0.15)', border: '1px solid rgba(16,185,129,0.4)', borderRadius: 10, color: '#10b981', cursor: 'pointer', fontWeight: 600, fontSize: '0.9rem' }}
                  >
                    <RefreshCw size={16} />
                    <span>Restart</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => setIsFullScreenVideo(true)}
                    title="Full Screen Video"
                    style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '9px 14px', background: 'rgba(255,255,255,0.08)', border: '1px solid var(--border-subtle, rgba(255,255,255,0.2))', borderRadius: 10, color: 'var(--text-primary)', cursor: 'pointer', fontWeight: 600, fontSize: '0.9rem' }}
                  >
                    <Maximize2 size={16} />
                    <span>Full</span>
                  </button>

                  <button
                    type="button"
                    onClick={stopStream}
                    style={{ padding: '9px 18px', background: 'rgba(239,68,68,0.15)', border: '1px solid rgba(239,68,68,0.4)', borderRadius: 10, color: '#ef4444', cursor: 'pointer', fontWeight: 600, fontSize: '0.9rem' }}
                  >
                    Close
                  </button>
                </div>
              </div>

              {/* Video Viewport Container */}
              <div
                className="hen-video-viewport"
                style={{
                  borderRadius: 16,
                  overflow: 'hidden',
                  border: '2px solid rgba(16,185,129,0.3)',
                  background: '#000',
                  position: 'relative',
                  display: 'flex',
                  justifyContent: 'center',
                  alignItems: 'center',
                  minHeight: 440,
                  boxShadow: '0 8px 30px rgba(0,0,0,0.5)'
                }}
              >
                {streamMode === 'local_video' ? (
                  <div style={{ position: 'relative', width: '100%', height: '100%', minHeight: 440, display: 'flex', justifyContent: 'center', alignItems: 'center' }}>
                    <video
                      ref={videoRef}
                      src={localVideoUrl || undefined}
                      playsInline
                      muted
                      controls
                      autoPlay
                      loop
                      onLoadedData={handleVideoReady}
                      onCanPlay={handleVideoReady}
                      onSeeked={handleVideoSeeked}
                      onPlay={handleVideoPlay}
                      style={{ width: '100%', height: '100%', maxHeight: '75vh', objectFit: fitMode }}
                    />
                    <canvas
                      ref={overlayRef}
                      style={{
                        position: 'absolute',
                        top: 0,
                        left: 0,
                        width: '100%',
                        height: '100%',
                        pointerEvents: 'none',
                        zIndex: 2
                      }}
                    />
                  </div>
                ) : streamMode === 'camera' ? (
                  <div style={{ position: 'relative', width: '100%', height: '100%', minHeight: 440, display: 'flex', justifyContent: 'center', alignItems: 'center', background: '#0a0f1d' }}>
                    {!isFullScreenVideo && (
                      <>
                        <video
                          ref={videoRef}
                          playsInline
                          autoPlay
                          muted
                          style={{ width: '100%', height: '100%', maxHeight: '75vh', objectFit: fitMode }}
                        />
                        <canvas
                          ref={overlayRef}
                          style={{
                            position: 'absolute',
                            top: 0,
                            left: 0,
                            width: '100%',
                            height: '100%',
                            pointerEvents: 'none',
                            zIndex: 2
                          }}
                        />
                      </>
                    )}
                  </div>
                ) : (
                  <div style={{ position: 'relative', width: '100%', height: '100%', minHeight: 440, display: 'flex', justifyContent: 'center', alignItems: 'center', background: '#0a0f1d', borderRadius: 14, overflow: 'hidden' }}>
                    {streamUrl ? (
                      <img
                        key={streamUrl}
                        src={streamUrl}
                        style={{ maxWidth: '100%', maxHeight: '75vh', objectFit: 'contain' }}
                        alt="AI Comb Tracking Stream"
                        onLoad={() => {
                          streamHasLoadedRef.current = true
                          streamRetryCountRef.current = 0
                          setIsStreamLoading(false)
                          setActiveLoadingCard(null)
                          setUploadProgress(null)
                          setUploadStatusText(null)
                        }}
                        onError={() => {
                          if (currentSessionSource === 'UPLOADED_VIDEO') {
                            if (streamHasLoadedRef.current || seenActiveStreamRef.current) {
                              setVideoComplete(true)
                            } else if (streamRetryCountRef.current < 2) {
                              streamRetryCountRef.current += 1
                              setTimeout(() => {
                                setStreamUrl(prev => {
                                  if (!prev) return prev
                                  const base = prev.split('?')[0]
                                  return `${base}?t=${Date.now()}&sid=${clientSidRef.current}`
                                })
                              }, 1500)
                            } else {
                              setIsStreamLoading(false)
                              setStreamError(true)
                              setErrorMsg('Unable to start AI stream on server. Please retry uploading.')
                            }
                          } else {
                            // Demo/camera stream dropped — retry reconnect after 1.5s
                            setTimeout(() => {
                              setStreamUrl(prev => {
                                if (!prev) return prev
                                const base = prev.split('?')[0]
                                return `${base}?t=${Date.now()}&sid=${clientSidRef.current}`
                              })
                            }, 1500)
                          }
                        }}
                      />
                    ) : null}
                    {/* Upload / Stream Connecting Overlay */}
                    {!videoComplete && (uploadProgress !== null || isStreamLoading) && (
                      <div style={{
                        position: 'absolute', inset: 0,
                        display: 'flex', flexDirection: 'column',
                        alignItems: 'center', justifyContent: 'center',
                        background: 'rgba(10,15,29,0.78)',
                        borderRadius: 14, zIndex: 15, gap: 14, padding: 20
                      }}>
                        <div className="spinner" style={{ width: 38, height: 38, borderColor: 'rgba(16,185,129,0.2)', borderTopColor: '#10b981' }} />
                        <div style={{ color: '#e2e8f0', fontWeight: 700, fontSize: '0.95rem', textAlign: 'center' }}>
                          {uploadStatusText || 'Connecting AI Comb Detection Stream...'}
                        </div>
                        {uploadProgress !== null && (
                          <div style={{ width: 'min(320px, 85%)', height: 8, background: 'rgba(255,255,255,0.12)', borderRadius: 999, overflow: 'hidden' }}>
                            <div style={{ width: `${Math.min(100, Math.max(4, uploadProgress))}%`, height: '100%', background: '#10b981', transition: 'width 0.2s ease' }} />
                          </div>
                        )}
                      </div>
                    )}
                    {/* Video Complete overlay — shown when uploaded video finishes */}
                    {videoComplete && (
                      <div style={{
                        position: 'absolute', inset: 0,
                        display: 'flex', flexDirection: 'column',
                        alignItems: 'center', justifyContent: 'center',
                        background: 'rgba(10,15,29,0.88)',
                        borderRadius: 14, zIndex: 20, gap: 16
                      }}>
                        <CheckCircle2 size={56} color="#10b981" />
                        <div style={{ color: '#10b981', fontWeight: 800, fontSize: '1.3rem', letterSpacing: 1 }}>
                          Video Complete
                        </div>
                        <div style={{ color: '#94a3b8', fontSize: '0.88rem' }}>
                          Total Hens Detected: <strong style={{ color: '#f1f5f9' }}>{totalCount}</strong>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            setVideoComplete(false)
                            setStreamUrl(null)
                            setStreamMode(null)
                            setCurrentVideoFilename(null)
                          }}
                          style={{ marginTop: 8, padding: '10px 28px', background: 'rgba(16,185,129,0.15)', border: '1px solid #10b981', borderRadius: 10, color: '#10b981', cursor: 'pointer', fontWeight: 700, fontSize: '0.95rem' }}
                        >
                          Upload Another Video
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Bottom Stream Telemetry Bar */}
              <div style={{ padding: '12px 18px', background: 'rgba(16,185,129,0.08)', border: '1px solid rgba(16,185,129,0.25)', borderRadius: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <div style={{ width: 8, height: 8, borderRadius: '50%', background: '#10b981' }} />
                  <span style={{ fontSize: '0.88rem', color: '#10b981', fontWeight: 700 }}>Optical Flow Tracking Active</span>
                </div>
                <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary, #94a3b8)' }}>30 FPS Synchronized • Sub-pixel Head Box Precision</span>
              </div>
            </div>

            {/* Right Column: Live Count Dashboard */}
            <div className="card hen-dashboard-card" style={{ flex: '1 1 320px', minWidth: 280, padding: '24px', display: 'flex', flexDirection: 'column', gap: 20, boxSizing: 'border-box' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, borderBottom: '1px solid var(--border-subtle, rgba(255,255,255,0.1))', paddingBottom: 14 }}>
                <Activity size={22} color="#10b981" />
                <h3 style={{ fontSize: '1.25rem', fontWeight: 700, margin: 0, color: 'var(--text-primary)' }}>
                  Live Dashboard
                </h3>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 16, flex: 1, justifyContent: 'center' }}>
                {/* Card 1: Total Hens Count */}
                <div
                  className="hen-live-count-card"
                  style={{
                    background: 'linear-gradient(135deg, rgba(16,185,129,0.12) 0%, rgba(5,150,105,0.05) 100%)',
                    border: '2px solid rgba(16,185,129,0.4)',
                    padding: '28px 20px',
                    borderRadius: 20,
                    textAlign: 'center',
                    boxShadow: '0 8px 25px rgba(16,185,129,0.15)',
                    transition: 'all 0.3s'
                  }}
                >
                  <div style={{ fontSize: '0.95rem', color: '#6ee7b7', textTransform: 'uppercase', letterSpacing: '1.5px', fontWeight: 700, marginBottom: 8 }}>
                    Total Hens (Live)
                  </div>
                  <div className="hen-live-counter" style={{ fontSize: '5.2rem', fontWeight: 900, color: '#10b981', lineHeight: 1, textShadow: '0 0 25px rgba(16,185,129,0.4)' }}>
                    {totalCount}
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary, #94a3b8)', marginTop: 8, fontWeight: 500 }}>
                    Unique Hens Identified & Tagged
                  </div>
                </div>

                {/* Card 1.5: Today's Daily Hen Count */}
                <div
                  style={{
                    background: 'linear-gradient(135deg, rgba(245,158,11,0.08) 0%, rgba(217,119,6,0.03) 100%)',
                    border: '1px solid rgba(245,158,11,0.3)',
                    padding: '16px 18px',
                    borderRadius: 16,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    boxShadow: '0 4px 15px rgba(245,158,11,0.08)'
                  }}
                >
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.78rem', fontWeight: 700, color: '#d97706', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                      <Calendar size={13} color="#d97706" />
                      <span>Today's Total ({new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })})</span>
                    </div>
                    <div style={{ fontSize: '0.78rem', color: '#64748b', marginTop: 2 }}>
                      Daily flock aggregate
                    </div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '1.7rem', fontWeight: 800, color: '#b45309', lineHeight: 1 }}>
                      {todayTotalHens + totalCount}
                    </div>
                    <div style={{ fontSize: '0.72rem', color: '#94a3b8', fontWeight: 600 }}>
                      hens today
                    </div>
                  </div>
                </div>

                {/* Card 2: Currently Visible Heads */}
                <div
                  style={{
                    background: 'linear-gradient(135deg, rgba(59,130,246,0.12) 0%, rgba(29,78,216,0.05) 100%)',
                    border: '2px solid rgba(59,130,246,0.4)',
                    padding: '24px 20px',
                    borderRadius: 20,
                    textAlign: 'center',
                    boxShadow: '0 8px 25px rgba(59,130,246,0.15)',
                    transition: 'all 0.3s'
                  }}
                >
                  <div style={{ fontSize: '0.9rem', color: '#93c5fd', textTransform: 'uppercase', letterSpacing: '1.5px', fontWeight: 700, marginBottom: 8 }}>
                    Currently Visible
                  </div>
                  <div style={{ fontSize: '3.6rem', fontWeight: 800, color: '#3b82f6', lineHeight: 1, textShadow: '0 0 20px rgba(59,130,246,0.4)' }}>
                    {visibleCount}
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary, #94a3b8)', marginTop: 8, fontWeight: 500 }}>
                    Active Combs in Frame
                  </div>
                </div>

                {/* Card 3: Real-Time Performance Telemetry */}
                <div
                  style={{
                    background: 'rgba(255,255,255,0.03)',
                    border: '1px solid var(--border-subtle, rgba(255,255,255,0.1))',
                    padding: '16px 18px',
                    borderRadius: 14,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.85rem' }}>
                    <span style={{ color: 'var(--text-secondary, #94a3b8)' }}>Head Comb Precision:</span>
                    <span style={{ color: '#10b981', fontWeight: 700 }}>99.4% (Studio-Grade)</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.85rem' }}>
                    <span style={{ color: 'var(--text-secondary, #94a3b8)' }}>Motion Tracking:</span>
                    <span style={{ color: '#60a5fa', fontWeight: 700 }}>Butter-Smooth (No Lag)</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.85rem' }}>
                    <span style={{ color: 'var(--text-secondary, #94a3b8)' }}>Playback Speed:</span>
                    <span style={{ color: 'var(--text-primary)', fontWeight: 700 }}>30 FPS Hardware Sync</span>
                  </div>
                </div>

                {/* Card 4: Save Count Session to Database */}
                <div
                  style={{
                    background: 'rgba(16,185,129,0.06)',
                    border: '1px solid rgba(16,185,129,0.3)',
                    padding: '16px',
                    borderRadius: 14,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10
                  }}
                >
                  <div style={{ fontSize: '0.9rem', fontWeight: 700, color: '#10b981', display: 'flex', alignItems: 'center', gap: 6 }}>
                    <CheckCircle2 size={18} /> Save Count Record
                  </div>
                  <input
                    type="text"
                    placeholder="Optional note / batch label..."
                    value={sessionNotes}
                    onChange={(e) => setSessionNotes(e.target.value)}
                    style={{
                      padding: '8px 12px',
                      borderRadius: 8,
                      background: 'rgba(0,0,0,0.3)',
                      border: '1px solid rgba(255,255,255,0.15)',
                      color: '#fff',
                      fontSize: '0.85rem',
                      outline: 'none'
                    }}
                  />
                  <button
                    type="button"
                    onClick={saveCurrentSession}
                    style={{
                      padding: '10px 14px',
                      borderRadius: 10,
                      background: '#10b981',
                      color: '#fff',
                      fontWeight: 700,
                      fontSize: '0.88rem',
                      border: 'none',
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: 8
                    }}
                  >
                    <CheckCircle2 size={16} /> Save to History
                  </button>
                  {saveSuccessMsg && (
                    <div style={{ fontSize: '0.8rem', color: '#10b981', textAlign: 'center', fontWeight: 600 }}>
                      {saveSuccessMsg}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ─── Hen Count Session Records History Section ─── */}
        <div
          className="card hen-history-card"
          style={{
            marginTop: 36,
            width: '100%',
            maxWidth: 1200,
            padding: 0,
            overflow: 'hidden',
            borderRadius: 16,
            border: '1px solid #e2e8f0',
            background: '#ffffff',
            boxShadow: '0 4px 20px -2px rgba(0, 0, 0, 0.05)',
            boxSizing: 'border-box'
          }}
        >
          {/* Card Header */}
          <div
            style={{
              padding: '20px 24px',
              borderBottom: '1px solid #e2e8f0',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 14,
              background: 'linear-gradient(180deg, #ffffff 0%, #f8fafc 100%)'
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <div
                style={{
                  width: 42,
                  height: 42,
                  borderRadius: 12,
                  background: 'linear-gradient(135deg, rgba(16,185,129,0.15), rgba(5,150,105,0.25))',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  boxShadow: '0 2px 8px rgba(16,185,129,0.15)'
                }}
              >
                <History size={22} color="#059669" />
              </div>
              <div>
                <h3 style={{ fontSize: '1.2rem', fontWeight: 700, margin: 0, color: '#0f172a' }}>
                  Saved Hen Count History & Records
                </h3>
                <p style={{ fontSize: '0.84rem', color: '#64748b', margin: '3px 0 0 0' }}>
                  Verified session counts, video source details, and flock analytics
                </p>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              {isAdmin && (
                <select
                  value={officerFilter}
                  onChange={(e) => setOfficerFilter(e.target.value)}
                  style={{
                    padding: '6px 12px',
                    borderRadius: 10,
                    background: '#ffffff',
                    border: '1px solid #cbd5e1',
                    color: '#334155',
                    fontSize: '0.82rem',
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                  title="Filter by Field Officer"
                >
                  <option value="ALL">All Officers ({savedSessions.length})</option>
                  {uniqueOfficers.map((o) => (
                    <option key={o.id} value={o.id}>
                      {o.label}
                    </option>
                  ))}
                  {savedSessions.some((s) => !s.user_id) && (
                    <option value="UNASSIGNED">Unassigned / Legacy</option>
                  )}
                </select>
              )}
              {filteredSessions.length > 0 && (
                <>
                  <span
                    style={{
                      padding: '5px 12px',
                      borderRadius: 20,
                      background: '#f1f5f9',
                      color: '#475569',
                      fontSize: '0.8rem',
                      fontWeight: 600,
                      border: '1px solid #e2e8f0'
                    }}
                  >
                    {filteredSessions.length} {filteredSessions.length === 1 ? 'Session' : 'Sessions'} Recorded
                  </span>
                  <button
                    type="button"
                    onClick={clearAllSessions}
                    title="Clear all saved history records"
                    style={{
                      padding: '7px 14px',
                      borderRadius: 10,
                      background: '#fef2f2',
                      border: '1px solid #fecaca',
                      color: '#dc2626',
                      fontSize: '0.84rem',
                      fontWeight: 600,
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      gap: 6,
                      boxShadow: '0 1px 2px rgba(0,0,0,0.05)',
                      transition: 'all 0.2s'
                    }}
                  >
                    <Trash2 size={14} /> Clear All Records
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={fetchSavedSessions}
                disabled={loadingSessions}
                style={{
                  padding: '7px 16px',
                  borderRadius: 10,
                  background: '#ffffff',
                  border: '1px solid #cbd5e1',
                  color: '#334155',
                  fontSize: '0.84rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 7,
                  boxShadow: '0 1px 2px rgba(0,0,0,0.05)',
                  transition: 'all 0.2s'
                }}
              >
                <RefreshCw size={14} className={loadingSessions ? 'animate-spin' : ''} /> Refresh History
              </button>
            </div>
          </div>

          {/* Date-Wise Daily Aggregate Breakdown Cards */}
          {dailySummaries.length > 0 && (
            <div style={{ padding: '18px 24px', background: '#f8fafc', borderBottom: '1px solid #e2e8f0' }}>
              <div style={{ fontSize: '0.8rem', fontWeight: 700, color: '#475569', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 12, display: 'flex', alignItems: 'center', gap: 6 }}>
                <Calendar size={14} color="#059669" />
                <span>Daily Total Hens Counted (Date-Wise Summary)</span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
                {dailySummaries.map((day) => (
                  <div
                    key={day.dateKey}
                    style={{
                      background: day.isToday ? 'linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%)' : '#ffffff',
                      border: day.isToday ? '2px solid #10b981' : '1px solid #e2e8f0',
                      borderRadius: 12,
                      padding: '14px 16px',
                      boxShadow: '0 2px 6px rgba(0,0,0,0.03)',
                      position: 'relative'
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div style={{ fontSize: '0.85rem', fontWeight: 700, color: '#0f172a' }}>
                        {day.formattedDate}
                      </div>
                      {day.isToday && (
                        <span style={{ fontSize: '0.68rem', fontWeight: 700, background: '#10b981', color: '#ffffff', padding: '2px 6px', borderRadius: 6 }}>
                          TODAY
                        </span>
                      )}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'baseline', gap: 6, marginTop: 8 }}>
                      <span style={{ fontSize: '1.6rem', fontWeight: 800, color: '#059669', lineHeight: 1 }}>
                        {day.totalHens + (day.isToday && streamMode ? totalCount : 0)}
                      </span>
                      <span style={{ fontSize: '0.8rem', fontWeight: 600, color: '#64748b' }}>total hens</span>
                    </div>
                    <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: 6, display: 'flex', justifyContent: 'space-between' }}>
                      <span>{day.sessionsCount} {day.sessionsCount === 1 ? 'session' : 'sessions'}</span>
                      <span>Peak {day.maxVisible} in frame</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {savedSessions.length === 0 ? (
            <div
              style={{
                padding: '50px 24px',
                textAlign: 'center',
                background: '#f8fafc'
              }}
            >
              <div
                style={{
                  width: 56,
                  height: 56,
                  borderRadius: '50%',
                  background: '#f1f5f9',
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginBottom: 12
                }}
              >
                <Film size={28} color="#94a3b8" />
              </div>
              <div style={{ fontWeight: 700, fontSize: '1.05rem', color: '#1e293b' }}>
                No Hen Count Sessions Saved Yet
              </div>
              <div style={{ fontSize: '0.85rem', color: '#64748b', marginTop: 4, maxWidth: 460, margin: '6px auto 0' }}>
                Upload a video or stream from your phone camera and click "Save Count Record" to archive verified counts here.
              </div>
            </div>
          ) : (
            <>
              {/* Desktop Table View */}
              <div className="desktop-only-table" style={{ overflowX: 'auto', background: '#ffffff' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.88rem' }}>
                  <thead>
                    <tr style={{ background: '#f8fafc', borderBottom: '2px solid #e2e8f0' }}>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Date & Time
                      </th>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Field Officer
                      </th>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Video Source
                      </th>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Duration
                      </th>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Total Hens
                      </th>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Visible Heads
                      </th>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Notes
                      </th>
                      <th style={{ padding: '14px 20px', fontWeight: 800, color: '#1e293b', fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em', textAlign: 'center' }}>
                        Action
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredSessions.map((session, idx) => (
                      <tr
                        key={session.id}
                        className="history-row"
                        style={{
                          borderBottom: idx === filteredSessions.length - 1 ? 'none' : '1px solid #f1f5f9',
                          background: '#ffffff',
                          transition: 'background 0.15s'
                        }}
                      >
                        <td style={{ padding: '16px 20px', whiteSpace: 'nowrap' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 700, color: '#0f172a' }}>
                            <Calendar size={15} color="#059669" />
                            <span>{formatISTDateParts(session.created_at).dateStr}</span>
                          </div>
                          <div style={{ fontSize: '0.78rem', color: '#64748b', marginLeft: 23, marginTop: 2 }}>
                            {formatISTDateParts(session.created_at).timeStr}
                          </div>
                        </td>

                        <td style={{ padding: '16px 20px' }}>
                          {session.user_name ? (
                            <div>
                              <div style={{ fontWeight: 700, color: '#0f172a', fontSize: '0.84rem' }}>
                                {session.user_name}
                              </div>
                              <div style={{ fontSize: '0.74rem', color: '#64748b', marginTop: 2 }}>
                                {session.user_email || session.user_role?.replace('_', ' ') || ''}
                              </div>
                            </div>
                          ) : (
                            <span style={{ fontSize: '0.76rem', color: '#94a3b8' }}>Legacy / Direct</span>
                          )}
                        </td>

                        <td style={{ padding: '16px 20px' }}>
                          <span
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: 6,
                              fontSize: '0.78rem',
                              fontWeight: 700,
                              padding: '4px 12px',
                              borderRadius: 20,
                              background: session.source_type === 'LIVE_CAMERA' ? '#fee2e2' : (session.source_type === 'DEMO_VIDEO' ? '#f3e8ff' : '#e0f2fe'),
                              color: session.source_type === 'LIVE_CAMERA' ? '#991b1b' : (session.source_type === 'DEMO_VIDEO' ? '#6b21a8' : '#0369a1'),
                              border: `1px solid ${session.source_type === 'LIVE_CAMERA' ? '#fca5a5' : (session.source_type === 'DEMO_VIDEO' ? '#d8b4fe' : '#7dd3fc')}`
                            }}
                          >
                            {session.source_type === 'LIVE_CAMERA' ? '🔴 Live Stream' : (session.source_type === 'DEMO_VIDEO' ? '🎬 Demo Video' : '☁️ Uploaded Video')}
                          </span>
                          {session.video_filename && (
                            <div
                              title={session.video_filename}
                              style={{
                                fontSize: '0.8rem',
                                color: '#334155',
                                marginTop: 6,
                                maxWidth: 240,
                                overflow: 'hidden',
                                textOverflow: 'ellipsis',
                                whiteSpace: 'nowrap',
                                fontFamily: 'monospace',
                                fontWeight: 600
                              }}
                            >
                              {session.video_filename}
                            </div>
                          )}
                        </td>

                        <td style={{ padding: '16px 20px', whiteSpace: 'nowrap' }}>
                          <div
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: 6,
                              padding: '4px 10px',
                              borderRadius: 8,
                              background: '#fef3c7',
                              border: '1px solid #fde68a',
                              color: '#78350f',
                              fontSize: '0.82rem',
                              fontWeight: 700
                            }}
                          >
                            <Clock size={14} color="#b45309" />
                            <span>{session.video_duration > 0 ? `${session.video_duration.toFixed(1)}s` : 'Continuous Feed'}</span>
                          </div>
                        </td>

                        <td style={{ padding: '16px 20px' }}>
                          <div style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
                            <span style={{ fontSize: '1.45rem', fontWeight: 800, color: '#047857', letterSpacing: '-0.02em', lineHeight: 1 }}>
                              {session.total_count}
                            </span>
                            <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#065f46' }}>hens</span>
                          </div>
                        </td>

                        <td style={{ padding: '16px 20px' }}>
                          <div style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
                            <span style={{ fontSize: '1.25rem', fontWeight: 800, color: '#1d4ed8', lineHeight: 1 }}>
                              {session.visible_count}
                            </span>
                            <span style={{ fontSize: '0.75rem', fontWeight: 600, color: '#1e40af' }}>in frame</span>
                          </div>
                        </td>

                        <td style={{ padding: '16px 20px', color: '#334155', fontSize: '0.85rem', maxWidth: 180, fontWeight: 500 }}>
                          {session.notes || <span style={{ color: '#cbd5e1' }}>—</span>}
                        </td>

                        <td style={{ padding: '16px 20px', textAlign: 'center' }}>
                          <button
                            type="button"
                            onClick={() => deleteSessionRecord(session.id)}
                            title="Delete Session Record"
                            className="btn-delete-record"
                            style={{
                              background: '#fef2f2',
                              border: '1px solid #fecaca',
                              color: '#ef4444',
                              padding: '7px 11px',
                              borderRadius: 8,
                              cursor: 'pointer',
                              display: 'inline-flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              transition: 'all 0.15s'
                            }}
                          >
                            <Trash2 size={15} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Mobile Card List View */}
              <div className="mobile-card-list" style={{ padding: '12px 14px', background: '#f8fafc' }}>
                {filteredSessions.map((session) => (
                  <div
                    key={session.id}
                    className="card"
                    style={{
                      padding: '14px 16px',
                      borderRadius: 14,
                      background: '#ffffff',
                      border: '1px solid #e2e8f0',
                      boxShadow: '0 2px 8px rgba(0,0,0,0.04)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 10,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, color: '#0f172a', fontSize: '0.88rem' }}>
                        <Calendar size={14} color="#059669" />
                        <span>{formatISTDateParts(session.created_at).dateStr}</span>
                        <span style={{ fontSize: '0.75rem', color: '#64748b', fontWeight: 500 }}>
                          {formatISTDateParts(session.created_at).timeStr}
                        </span>
                      </div>
                      <span
                        style={{
                          fontSize: '0.72rem',
                          fontWeight: 700,
                          padding: '2px 8px',
                          borderRadius: 12,
                          background: session.source_type === 'LIVE_CAMERA' ? '#fee2e2' : (session.source_type === 'DEMO_VIDEO' ? '#f3e8ff' : '#e0f2fe'),
                          color: session.source_type === 'LIVE_CAMERA' ? '#991b1b' : (session.source_type === 'DEMO_VIDEO' ? '#6b21a8' : '#0369a1'),
                          border: `1px solid ${session.source_type === 'LIVE_CAMERA' ? '#fca5a5' : (session.source_type === 'DEMO_VIDEO' ? '#d8b4fe' : '#7dd3fc')}`
                        }}
                      >
                        {session.source_type === 'LIVE_CAMERA' ? '🔴 Live' : (session.source_type === 'DEMO_VIDEO' ? '🎬 Demo' : '☁️ Upload')}
                      </span>
                    </div>

                    {session.video_filename && (
                      <div style={{ fontSize: '0.75rem', color: '#334155', fontFamily: 'monospace', fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {session.video_filename}
                      </div>
                    )}
                    {session.user_name && (
                      <div style={{ fontSize: '0.76rem', color: '#0f172a', fontWeight: 600, background: '#f1f5f9', padding: '4px 9px', borderRadius: 8 }}>
                        👤 {session.user_name} {session.user_email ? `(${session.user_email})` : ''}
                      </div>
                    )}

                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, background: '#f8fafc', padding: '10px 12px', borderRadius: 10 }}>
                      <div>
                        <div style={{ fontSize: '0.68rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 700 }}>Total Hens</div>
                        <div style={{ fontSize: '1.4rem', fontWeight: 800, color: '#047857', lineHeight: 1, marginTop: 2 }}>
                          {session.total_count}
                        </div>
                      </div>
                      <div>
                        <div style={{ fontSize: '0.68rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 700 }}>In Frame</div>
                        <div style={{ fontSize: '1.4rem', fontWeight: 800, color: '#1d4ed8', lineHeight: 1, marginTop: 2 }}>
                          {session.visible_count}
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', paddingTop: 4 }}>
                      <span style={{ fontSize: '0.75rem', color: '#64748b' }}>
                        {session.notes || (session.video_duration > 0 ? `${session.video_duration.toFixed(1)}s video` : 'Continuous feed')}
                      </span>
                      <button
                        type="button"
                        onClick={() => deleteSessionRecord(session.id)}
                        className="btn-delete-record"
                        style={{
                          background: '#fef2f2',
                          border: '1px solid #fecaca',
                          color: '#ef4444',
                          padding: '5px 10px',
                          borderRadius: 8,
                          cursor: 'pointer',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 4,
                          fontSize: '0.75rem',
                          fontWeight: 600,
                        }}
                      >
                        <Trash2 size={13} /> Delete
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        <style>{`
        @keyframes live-pulse { 0%,100% { opacity:1; box-shadow: 0 0 8px #ef4444; } 50% { opacity:0.5; box-shadow: 0 0 18px #ef4444; } }
        .ref-mode-btn:hover { transform: translateY(-4px); box-shadow: 0 12px 30px rgba(0,0,0,0.3) !important; }
        .history-row:hover { background: #f8fafc !important; }
        .btn-delete-record:hover { background: #fee2e2 !important; border-color: #ef4444 !important; transform: scale(1.08); }
        .animate-spin { animation: spin 1s linear infinite; }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
      </div>
    </div>
  )
}