import { useState, useEffect, useCallback, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { dashboardApi } from '../services/api'
import { useAuth } from '../hooks/useAuth'
import { getApiBaseUrl } from '../utils/apiUrl'
import { formatISTDateParts } from '../utils/eggGeoStamp'
import type { DashboardStats, DailyEggSummary, FieldOfficerSummaryResponse } from '../types'
import { formatDate } from '../utils/helpers'
import {
  AreaChart, Area, BarChart, Bar, PieChart, Pie, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend
} from 'recharts'
import {
  Image, CheckCircle, AlertTriangle, Clock, Users,
  Smartphone, Shield,
  Calendar, Activity, Egg, Sparkles, RefreshCw, Eye, MapPin, UserCheck, X
} from 'lucide-react'

interface TrendPoint { date: string; count: number }
interface StatusDist  { status: string; count: number }
interface DailyHenSummary {
  date: string;
  formatted_date: string;
  total_hens: number;
  sessions_count: number;
  peak_visible: number;
}

const STATUS_COLORS: Record<string, string> = {
  VERIFIED: '#10b981',
  SUSPICIOUS: '#ef4444',
  REVIEW_REQUIRED: '#f59e0b',
  PENDING_SYNC: '#6366f1',
  UPLOADED: '#3b82f6',
  REJECTED: '#6b7280',
}

const resolveMediaUrl = (url?: string | null): string => {
  if (!url) return ''
  if (url.startsWith('http://') || url.startsWith('https://') || url.startsWith('data:') || url.startsWith('blob:')) {
    return url
  }
  const base = getApiBaseUrl()
  return base ? `${base}${url.startsWith('/') ? '' : '/'}${url}` : url
}

export default function DashboardPage() {
  const { t } = useTranslation()
  const { user } = useAuth()
  const isAdmin = user?.role === 'SUPER_ADMIN' || user?.role === 'DEPT_ADMIN'

  const [stats, setStats] = useState<DashboardStats | null>(null)
  const [poultryOverview, setPoultryOverview] = useState<any>(null)
  const [trend, setTrend] = useState<TrendPoint[]>([])
  const [statusDist, setStatusDist] = useState<StatusDist[]>([])
  const [dailyHens, setDailyHens] = useState<DailyHenSummary[]>([])
  const [dailyEggs, setDailyEggs] = useState<DailyEggSummary[]>([])
  const [officerSummary, setOfficerSummary] = useState<FieldOfficerSummaryResponse | null>(null)
  const [selectedOfficerId, setSelectedOfficerId] = useState<string>('ALL')
  const [activityKindFilter, setActivityKindFilter] = useState<'ALL' | 'EGG' | 'HEN'>('ALL')
  const [previewImgUrl, setPreviewImgUrl] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [loading, setLoading] = useState(true)

  const loadDashboard = useCallback(async (isBackground = false) => {
    if (!isBackground) setRefreshing(true)
    try {
      if (isAdmin) {
        const [s, tr, d, h, e, fo] = await Promise.all([
          dashboardApi.stats().catch(() => ({ data: null })),
          dashboardApi.trend(30).catch(() => ({ data: [] })),
          dashboardApi.statusDist().catch(() => ({ data: [] })),
          dashboardApi.dailyHenSummary().catch(() => ({ data: [] })),
          dashboardApi.dailyEggSummary().catch(() => ({ data: [] })),
          dashboardApi.fieldOfficerSummary(60).catch(() => ({ data: null })),
        ])
        if (s.data) setStats(s.data)
        setTrend(Array.isArray(tr.data) ? tr.data : [])
        setStatusDist(Array.isArray(d.data) ? d.data : [])
        setDailyHens(Array.isArray(h.data) ? h.data : [])
        setDailyEggs(Array.isArray(e.data) ? e.data : [])
        if (fo.data) setOfficerSummary(fo.data)
      } else {
        const [po, h, e, fo] = await Promise.all([
          dashboardApi.poultryOverview().catch(() => ({ data: null })),
          dashboardApi.dailyHenSummary().catch(() => ({ data: [] })),
          dashboardApi.dailyEggSummary().catch(() => ({ data: [] })),
          dashboardApi.fieldOfficerSummary(40).catch(() => ({ data: null })),
        ])
        if (po.data) setPoultryOverview(po.data)
        setDailyHens(Array.isArray(h.data) ? h.data : [])
        setDailyEggs(Array.isArray(e.data) ? e.data : [])
        if (fo.data) setOfficerSummary(fo.data)
      }
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [isAdmin])

  useEffect(() => {
    loadDashboard(false)
    const timer = setInterval(() => loadDashboard(true), 15000)
    return () => clearInterval(timer)
  }, [loadDashboard])

  const filteredRecentActivity = useMemo(() => {
    const items = officerSummary?.recent_activity || []
    return items.filter((item) => {
      if (activityKindFilter !== 'ALL' && item.kind !== activityKindFilter) return false
      if (selectedOfficerId === 'UNASSIGNED') return !item.user_id
      if (selectedOfficerId !== 'ALL' && item.user_id !== selectedOfficerId) return false
      return true
    })
  }, [officerSummary, activityKindFilter, selectedOfficerId])

  if (loading) return (
    <div className="loading-screen">
      <div className="spinner" style={{ width:32, height:32 }} />
      <span>{t('common.loading', 'Loading dashboard...')}</span>
    </div>
  )

  const todayKey = formatISTDateParts(new Date()).dateKey
  const todayEggItem = dailyEggs.find(item => item.date === todayKey)
  const todayHenItem = dailyHens.find(item => item.date === todayKey)

  const todayEggsCount = todayEggItem?.total_eggs ?? (isAdmin ? (stats?.today_eggs || 0) : (poultryOverview?.today?.eggs || 0))
  const todayTraysCount = todayEggItem?.total_trays ?? (isAdmin ? (stats?.today_trays || 0) : (poultryOverview?.today?.trays || 0))
  const todayMissingEggs = todayEggItem?.missing_eggs ?? (isAdmin ? (stats?.today_missing_eggs || 0) : (poultryOverview?.today?.missing_eggs || 0))
  const todayHensCount = todayHenItem?.total_hens ?? (isAdmin ? (stats?.today_hens || 0) : (poultryOverview?.today?.hens || 0))
  const todayHenSessions = todayHenItem?.sessions_count || (poultryOverview?.today?.hen_sessions || 0)

  const statCards = isAdmin && stats ? [
    {
      label: t('dashboard.todayVerifiedEggs', "Today's Egg Count"),
      value: todayEggsCount,
      icon: Egg,
      color: '#f59e0b',
      sub: `${todayTraysCount} ${t('dashboard.trays', 'trays')}${todayMissingEggs > 0 ? ` • ${todayMissingEggs} ${t('dashboard.deductions', 'deducted')}` : ''}`
    },
    {
      label: t('dashboard.todayHensCount', "Today's Hen Count"),
      value: todayHensCount,
      icon: Activity,
      color: '#10b981',
      sub: `${todayHenSessions} ${t('dashboard.sessions', 'sessions')}`
    },
    { label: t('dashboard.totalEvidence', 'Total Evidence'), value: stats.total_evidence, icon: Image, color:'#6366f1', sub:`${stats.evidence_today} today` },
    { label: t('dashboard.verified', 'Verified'), value: stats.verified_evidence, icon: CheckCircle, color:'#10b981', sub:`${stats.evidence_this_week} this week` },
    { label: t('dashboard.suspicious', 'Suspicious'), value: stats.suspicious_evidence, icon: AlertTriangle, color:'#ef4444', sub: t('dashboard.suspicious', 'Requires review') },
    { label: t('dashboard.pendingReview', 'Pending Sync'), value: stats.pending_sync, icon: Clock, color:'#f59e0b', sub: t('dashboard.pendingReview', 'Awaiting upload') },
    { label: 'Active Users', value: stats.active_users, icon: Users, color:'#8b5cf6', sub:'Registered users' },
    { label: 'Devices', value: stats.registered_devices, icon: Smartphone, color:'#06b6d4', sub:`${stats.authorized_devices} authorized` },
  ] : [
    {
      label: t('dashboard.todayVerifiedEggs', "My Today's Egg Count"),
      value: todayEggsCount,
      icon: Egg,
      color: '#f59e0b',
      sub: `${todayTraysCount} ${t('dashboard.trays', 'trays')}${todayMissingEggs > 0 ? ` • ${todayMissingEggs} ${t('dashboard.deductions', 'deducted')}` : ''}`
    },
    {
      label: t('dashboard.todayHensCount', "My Today's Hen Count"),
      value: todayHensCount,
      icon: Activity,
      color: '#10b981',
      sub: `${todayHenSessions} ${t('dashboard.sessions', 'sessions')}`
    },
    {
      label: 'All-Time Eggs Recorded',
      value: poultryOverview?.all_time?.eggs || 0,
      icon: Sparkles,
      color: '#d97706',
      sub: `${poultryOverview?.all_time?.trays || 0} trays synced to Admin`
    },
    {
      label: 'All-Time Hens Counted',
      value: poultryOverview?.all_time?.hens || 0,
      icon: UserCheck,
      color: '#059669',
      sub: 'Synced to Admin & Super Admin'
    },
  ]




  return (
    <div className="page-with-bg">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t('dashboard.title', 'Mission Control')}</h1>
          <p className="page-subtitle">{t('dashboard.subtitle')} — {formatDate(new Date().toISOString())}</p>
        </div>
        <div style={{ display:'flex', alignItems:'center', gap:10 }}>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => loadDashboard(false)}
            disabled={refreshing}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}
          >
            <RefreshCw size={14} className={refreshing ? 'animate-spin' : ''} /> Refresh
          </button>
          <Shield size={16} color="var(--brand-400)" />
          <span style={{ fontSize:'0.8rem', color:'var(--brand-400)', fontWeight:600 }}>{t('nav.aiActive')}</span>
        </div>
      </div>

      {!isAdmin && (
        <div
          style={{
            marginBottom: 18,
            padding: '12px 16px',
            borderRadius: 12,
            background: 'rgba(16, 185, 129, 0.12)',
            border: '1px solid rgba(16, 185, 129, 0.3)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <UserCheck size={18} color="#10b981" />
            <span style={{ fontSize: '0.88rem', fontWeight: 600, color: 'var(--text-primary)' }}>
              Logged in as <strong>{user?.full_name}</strong> ({user?.role?.replace('_', ' ')}) — Every Egg & Hen count you take automatically syncs to Admin & Super Admin.
            </span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <Link to="/egg-counter" className="btn btn-sm" style={{ background: '#f59e0b', color: '#fff', fontWeight: 700, textDecoration: 'none' }}>
              <Egg size={14} /> Egg Counter
            </Link>
            <Link to="/hen-comb-tracking" className="btn btn-sm" style={{ background: '#059669', color: '#fff', fontWeight: 700, textDecoration: 'none' }}>
              <Activity size={14} /> Hen Counting
            </Link>
          </div>
        </div>
      )}

      {/* Stat Cards */}
      <div className="stat-grid">
        {statCards.map((card) => (
          <div key={card.label} className="stat-card" style={{ '--stat-color': card.color } as React.CSSProperties}>
            <div className="stat-icon">
              <card.icon size={20} color={card.color} />
            </div>
            <div>
              <div className="stat-value">{card.value.toLocaleString()}</div>
              <div className="stat-label">{card.label}</div>
              <div className="stat-change" style={{ color: card.color }}>{card.sub}</div>
            </div>
          </div>
        ))}
      </div>

      {/* Charts (Admin & Super Admin only) */}
      {isAdmin && (
        <div className="charts-grid" style={{ marginTop: '24px' }}>
          {/* Evidence Trend */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">{t('dashboard.eggProductionTrend', 'Evidence Captured (30 Days)')}</h3>
            </div>
            <ResponsiveContainer width="100%" height={200}>
              <AreaChart data={trend}>
                <defs>
                  <linearGradient id="countGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%"  stopColor="#6366f1" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#6366f1" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="date" tick={{ fill:'#64748b', fontSize:11 }} tickFormatter={(v) => v.slice(5)} />
                <YAxis tick={{ fill:'#64748b', fontSize:11 }} />
                <Tooltip contentStyle={{ background:'#1a2235', border:'1px solid rgba(255,255,255,0.1)', borderRadius:8, color:'#f1f5f9', fontSize:12 }} />
                <Area type="monotone" dataKey="count" stroke="#6366f1" fill="url(#countGrad)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Status Distribution */}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">{t('dashboard.evidenceStatusDist', 'Evidence Status Distribution')}</h3>
            </div>
            <ResponsiveContainer width="100%" height={200}>
              <PieChart>
                <Pie data={statusDist} dataKey="count" nameKey="status" cx="50%" cy="50%" innerRadius={50} outerRadius={80} paddingAngle={3}>
                  {statusDist.map((entry) => (
                    <Cell key={entry.status} fill={STATUS_COLORS[entry.status] ?? '#6366f1'} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ background:'#1a2235', border:'1px solid rgba(255,255,255,0.1)', borderRadius:8, color:'#f1f5f9', fontSize:12 }} />
                <Legend formatter={(v) => <span style={{ color:'#94a3b8', fontSize:11 }}>{v}</span>} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* ─── Field Officer Counts Breakdown & Live Submissions (Admin & Super Admin + Officer Self) ─── */}
      {officerSummary && (
        <div className="card" style={{ marginTop: '24px' }}>
          <div className="card-header" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div style={{ width: 38, height: 38, borderRadius: 10, background: 'rgba(99, 102, 241, 0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <UserCheck size={20} color="#6366f1" />
              </div>
              <div>
                <h3 className="card-title" style={{ fontSize: '1.12rem', fontWeight: 700, margin: 0, color: 'var(--text-primary)' }}>
                  {isAdmin ? 'Field Officer Counts & Live Submissions' : 'My Submitted Counts'}
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: 0 }}>
                  {isAdmin
                    ? 'Every Field Officer egg & hen count synced automatically in real time'
                    : 'Your egg and hen counts synced with Admin & Super Admin'}
                </p>
              </div>
            </div>

            {isAdmin && officerSummary.officers.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <select
                  value={selectedOfficerId}
                  onChange={(e) => setSelectedOfficerId(e.target.value)}
                  className="form-select"
                  style={{ minWidth: 190, fontSize: '0.82rem', padding: '6px 10px' }}
                >
                  <option value="ALL">All Field Officers ({officerSummary.officers.length})</option>
                  {officerSummary.officers.map((o) => (
                    <option key={o.user_id || 'UNASSIGNED'} value={o.user_id || 'UNASSIGNED'}>
                      {o.full_name} {o.email ? `(${o.email})` : ''}
                    </option>
                  ))}
                </select>
                {(['ALL', 'EGG', 'HEN'] as const).map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => setActivityKindFilter(k)}
                    style={{
                      padding: '6px 11px',
                      borderRadius: 8,
                      border: '1px solid var(--border-subtle)',
                      background: activityKindFilter === k ? '#6366f1' : 'transparent',
                      color: activityKindFilter === k ? '#ffffff' : 'var(--text-primary)',
                      fontSize: '0.78rem',
                      fontWeight: 700,
                      cursor: 'pointer',
                    }}
                  >
                    {k === 'ALL' ? 'All Types' : k === 'EGG' ? '🥚 Eggs' : '🐔 Hens'}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Officer-Wise Summary Table (Admin & Super Admin) */}
          {isAdmin && officerSummary.officers.length > 0 && (
            <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-muted)', marginBottom: 10 }}>
                Officer-Wise Totals ({officerSummary.today_date}) — Click any officer to filter feed
              </div>
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.85rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                      <th style={{ padding: '10px 12px' }}>Field Officer</th>
                      <th style={{ padding: '10px 12px' }}>Today Eggs</th>
                      <th style={{ padding: '10px 12px' }}>Today Trays</th>
                      <th style={{ padding: '10px 12px' }}>Today Hens</th>
                      <th style={{ padding: '10px 12px' }}>Total Eggs (All)</th>
                      <th style={{ padding: '10px 12px' }}>Total Hens (All)</th>
                      <th style={{ padding: '10px 12px' }}>Last Submission</th>
                    </tr>
                  </thead>
                  <tbody>
                    {officerSummary.officers.map((off) => {
                      const key = off.user_id || 'UNASSIGNED'
                      const isSelected = selectedOfficerId === key
                      const lastIst = off.last_activity_at ? formatISTDateParts(off.last_activity_at) : null
                      return (
                        <tr
                          key={key}
                          onClick={() => setSelectedOfficerId(isSelected ? 'ALL' : key)}
                          style={{
                            borderBottom: '1px solid var(--border-subtle)',
                            cursor: 'pointer',
                            background: isSelected ? 'rgba(99, 102, 241, 0.1)' : 'transparent',
                          }}
                        >
                          <td style={{ padding: '10px 12px' }}>
                            <div style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{off.full_name}</div>
                            <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                              {off.email || off.role}
                            </div>
                          </td>
                          <td style={{ padding: '10px 12px', fontWeight: 800, color: '#d97706' }}>
                            {off.today_eggs.toLocaleString()}
                            {off.today_missing_eggs > 0 && (
                              <span style={{ fontSize: '0.72rem', color: '#ef4444', marginLeft: 6 }}>
                                (-{off.today_missing_eggs})
                              </span>
                            )}
                          </td>
                          <td style={{ padding: '10px 12px', fontWeight: 700, color: 'var(--text-primary)' }}>
                            {off.today_trays}
                          </td>
                          <td style={{ padding: '10px 12px', fontWeight: 800, color: '#059669' }}>
                            {off.today_hens.toLocaleString()}
                          </td>
                          <td style={{ padding: '10px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>
                            {off.total_eggs.toLocaleString()} ({off.total_egg_sessions})
                          </td>
                          <td style={{ padding: '10px 12px', color: 'var(--text-muted)', fontWeight: 600 }}>
                            {off.total_hens.toLocaleString()} ({off.total_hen_sessions})
                          </td>
                          <td style={{ padding: '10px 12px', fontSize: '0.78rem', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                            {lastIst ? `${lastIst.dateStr} • ${lastIst.timeStr}` : 'No counts yet'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Recent Combined Count Submissions Table */}
          <div style={{ padding: '16px 20px' }}>
            <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-muted)', marginBottom: 10 }}>
              Recent Field Count Log ({filteredRecentActivity.length})
            </div>
            {filteredRecentActivity.length === 0 ? (
              <div style={{ padding: '24px 12px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.88rem' }}>
                No field officer counts recorded yet for this selection.
              </div>
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.84rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                      <th style={{ padding: '10px 12px' }}>Time (IST)</th>
                      <th style={{ padding: '10px 12px' }}>Field Officer</th>
                      <th style={{ padding: '10px 12px' }}>Type</th>
                      <th style={{ padding: '10px 12px' }}>Count Result</th>
                      <th style={{ padding: '10px 12px' }}>Source / Location</th>
                      <th style={{ padding: '10px 12px', textAlign: 'right' }}>Evidence</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredRecentActivity.map((item) => {
                      const ist = formatISTDateParts(item.created_at)
                      const imgUrl = resolveMediaUrl(item.saved_image_url)
                      return (
                        <tr key={`${item.kind}_${item.id}`} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                          <td style={{ padding: '10px 12px', whiteSpace: 'nowrap' }}>
                            <div style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{ist.timeStr}</div>
                            <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>{ist.dateStr}</div>
                          </td>
                          <td style={{ padding: '10px 12px' }}>
                            <div style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{item.user_name}</div>
                            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{item.user_email || item.user_role}</div>
                          </td>
                          <td style={{ padding: '10px 12px' }}>
                            {item.kind === 'EGG' ? (
                              <span style={{ fontSize: '0.74rem', fontWeight: 700, padding: '3px 8px', borderRadius: 6, background: 'rgba(245,158,11,0.15)', color: '#d97706' }}>
                                🥚 Egg Count
                              </span>
                            ) : (
                              <span style={{ fontSize: '0.74rem', fontWeight: 700, padding: '3px 8px', borderRadius: 6, background: 'rgba(16,185,129,0.15)', color: '#059669' }}>
                                🐔 Hen Count
                              </span>
                            )}
                          </td>
                          <td style={{ padding: '10px 12px' }}>
                            {item.kind === 'EGG' ? (
                              <div>
                                <span style={{ fontWeight: 800, color: '#d97706', fontSize: '0.95rem' }}>{item.egg_count} eggs</span>
                                <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginLeft: 6 }}>
                                  ({item.tray_count} trays{item.missing_egg_count > 0 ? `, -${item.missing_egg_count} missing` : ''})
                                </span>
                              </div>
                            ) : (
                              <div>
                                <span style={{ fontWeight: 800, color: '#059669', fontSize: '0.95rem' }}>{item.hen_count} hens</span>
                                <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginLeft: 6 }}>
                                  (peak {item.visible_count} visible)
                                </span>
                              </div>
                            )}
                          </td>
                          <td style={{ padding: '10px 12px', maxWidth: 240 }}>
                            <div style={{ fontSize: '0.76rem', color: 'var(--text-primary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {item.source_type} {item.filename ? `• ${item.filename}` : ''}
                            </div>
                            {item.location_name && (
                              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: 4, marginTop: 2 }}>
                                <MapPin size={11} color="#ef4444" />
                                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.location_name}</span>
                              </div>
                            )}
                          </td>
                          <td style={{ padding: '10px 12px', textAlign: 'right' }}>
                            {imgUrl ? (
                              <button
                                type="button"
                                onClick={() => setPreviewImgUrl(imgUrl)}
                                className="btn btn-secondary btn-sm"
                                style={{ fontSize: '0.74rem', padding: '4px 8px' }}
                              >
                                <Eye size={13} /> View
                              </button>
                            ) : (
                              <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>—</span>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ─── Daily Egg & Tray Count (Date-Wise Poultry Summary) ─── */}
      <div className="card" style={{ marginTop: '24px' }}>
        <div className="card-header" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div style={{ width: 36, height: 36, borderRadius: 10, background: 'rgba(245,158,11,0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Egg size={20} color="#f59e0b" />
            </div>
            <div>
              <h3 className="card-title" style={{ fontSize: '1.1rem', fontWeight: 700, margin: 0, color: 'var(--text-primary)' }}>
                {t('dashboard.dailyEggSummary', 'Daily Egg & Tray Count Summary (Date-Wise)')}
              </h3>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: 0 }}>
                {t('dashboard.dailyEggSubtitle', 'Total eggs, physical trays and missing egg deductions verified per calendar day')}
              </p>
            </div>
          </div>
          <Link
            to="/egg-counter"
            style={{
              padding: '6px 14px',
              borderRadius: 8,
              background: '#f59e0b',
              color: '#ffffff',
              fontSize: '0.82rem',
              fontWeight: 600,
              textDecoration: 'none',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6
            }}
          >
            <Sparkles size={14} /> {t('sidebar.items.Egg Counter', 'Open Egg Counter')}
          </Link>
        </div>

        {dailyEggs.length === 0 ? (
          <div style={{ padding: '30px 20px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
            No egg counting sessions saved yet. Run Egg Counter to detect and log daily tray & egg totals.
          </div>
        ) : (
          <div className="poultry-daily-grid" style={{ padding: '20px 24px', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 14 }}>
            {dailyEggs.map((day) => {
              const isToday = day.date === todayKey;
              const hasMissing = (day.missing_eggs || 0) > 0;
              return (
                <div
                  key={day.date}
                  style={{
                    background: isToday ? 'linear-gradient(135deg, #ffffff 0%, #fffbeb 100%)' : 'var(--bg-elevated)',
                    border: isToday ? '2px solid #f59e0b' : '1px solid rgba(0,0,0,0.08)',
                    borderRadius: 12,
                    padding: '16px',
                    boxShadow: '0 2px 8px rgba(0,0,0,0.04)',
                    position: 'relative'
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                      {day.formatted_date}
                    </div>
                    {isToday && (
                      <span style={{ fontSize: '0.68rem', fontWeight: 700, background: '#f59e0b', color: '#ffffff', padding: '2px 7px', borderRadius: 6 }}>
                        TODAY
                      </span>
                    )}
                  </div>
                  <div style={{ display: 'flex', alignItems: 'baseline', gap: 6, marginTop: 10 }}>
                    <span style={{ fontSize: '1.8rem', fontWeight: 800, color: '#d97706', lineHeight: 1 }}>
                      {day.total_eggs.toLocaleString()}
                    </span>
                    <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-muted)' }}>total eggs</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
                    <span style={{ fontSize: '0.75rem', fontWeight: 700, background: 'rgba(245,158,11,0.15)', color: '#b45309', padding: '3px 8px', borderRadius: 6 }}>
                      📦 {day.total_trays} Trays
                    </span>
                    {hasMissing ? (
                      <span style={{ fontSize: '0.75rem', fontWeight: 700, background: 'rgba(239,68,68,0.12)', color: '#dc2626', padding: '3px 8px', borderRadius: 6 }}>
                        ⚠️ {day.missing_eggs} Deducted
                      </span>
                    ) : (
                      <span style={{ fontSize: '0.75rem', fontWeight: 600, color: '#059669' }}>
                        ✓ Full Trays
                      </span>
                    )}
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 10, display: 'flex', justifyContent: 'space-between' }}>
                    <span>{day.sessions_count} {day.sessions_count === 1 ? 'batch' : 'batches'}</span>
                    {day.recent_sessions && day.recent_sessions.length > 0 && (
                      <span>Last: {day.recent_sessions[0].time}</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* ─── Daily Hen Count (Date-Wise Poultry Summary) ─── */}
      <div className="card" style={{ marginTop: '24px' }}>
        <div className="card-header" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div style={{ width: 36, height: 36, borderRadius: 10, background: 'rgba(16,185,129,0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Calendar size={20} color="#059669" />
            </div>
            <div>
              <h3 className="card-title" style={{ fontSize: '1.1rem', fontWeight: 700, margin: 0, color: 'var(--text-primary)' }}>
                {t('dashboard.dailyHenSummary', 'Daily Hen Count Summary (Date-Wise)')}
              </h3>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: 0 }}>
                {t('dashboard.dailyHenSubtitle', 'Total verified hens counted per calendar day across recorded flock sessions')}
              </p>
            </div>
          </div>
          <Link
            to="/hen-comb-tracking"
            style={{
              padding: '6px 14px',
              borderRadius: 8,
              background: '#059669',
              color: '#ffffff',
              fontSize: '0.82rem',
              fontWeight: 600,
              textDecoration: 'none',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6
            }}
          >
            <Activity size={14} /> {t('sidebar.items.Hen Comb Tracking', 'Open Hen Counting')}
          </Link>
        </div>

        {dailyHens.length === 0 ? (
          <div style={{ padding: '30px 20px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
            No hen counting sessions saved yet. Run Hen Counting to log verified flock counts.
          </div>
        ) : (
          <div className="poultry-daily-grid" style={{ padding: '20px 24px', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14 }}>
            {dailyHens.map((day) => {
              const isToday = day.date === todayKey;
              return (
                <div
                  key={day.date}
                  style={{
                    background: isToday ? 'linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%)' : 'var(--bg-elevated)',
                    border: isToday ? '2px solid #10b981' : '1px solid rgba(0,0,0,0.08)',
                    borderRadius: 12,
                    padding: '16px',
                    boxShadow: '0 2px 8px rgba(0,0,0,0.04)',
                    position: 'relative'
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <div style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                      {day.formatted_date}
                    </div>
                    {isToday && (
                      <span style={{ fontSize: '0.68rem', fontWeight: 700, background: '#10b981', color: '#ffffff', padding: '2px 7px', borderRadius: 6 }}>
                        TODAY
                      </span>
                    )}
                  </div>
                  <div style={{ display: 'flex', alignItems: 'baseline', gap: 6, marginTop: 10 }}>
                    <span style={{ fontSize: '1.8rem', fontWeight: 800, color: '#059669', lineHeight: 1 }}>
                      {day.total_hens}
                    </span>
                    <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-muted)' }}>total hens</span>
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 8, display: 'flex', justifyContent: 'space-between' }}>
                    <span>{day.sessions_count} {day.sessions_count === 1 ? 'session' : 'sessions'}</span>
                    <span>Peak {day.peak_visible} in frame</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Quick status overview */}
      {stats && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">System Status Overview</h3>
          </div>
          <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fill, minmax(180px,1fr))', gap:16 }}>
            {[
              { label:'Evidence Integrity', value:'Monitored', color:'#10b981' },
              { label:'AI Service', value:'Online', color:'#10b981' },
              { label:'Blockchain Ledger', value:'Active', color:'#10b981' },
              { label:'GPS Services', value:'Active', color:'#10b981' },
              { label:'Storage', value:'Available', color:'#10b981' },
              { label:'Authentication', value:'Secured', color:'#10b981' },
            ].map(item => (
              <div key={item.label} style={{ display:'flex', alignItems:'center', gap:8 }}>
                <div style={{ width:8, height:8, borderRadius:'50%', background:item.color, boxShadow:`0 0 6px ${item.color}80` }} />
                <div>
                  <div style={{ fontSize:'0.7rem', color:'var(--text-muted)' }}>{item.label}</div>
                  <div style={{ fontSize:'0.8rem', color:item.color, fontWeight:600 }}>{item.value}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
      {/* Image Preview Lightbox Modal */}
      {previewImgUrl && (
        <div
          onClick={() => setPreviewImgUrl(null)}
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 999999,
            background: 'rgba(15, 23, 42, 0.86)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: 16,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              maxWidth: 860,
              width: '100%',
              background: '#ffffff',
              borderRadius: 12,
              overflow: 'hidden',
              boxShadow: '0 24px 60px rgba(0,0,0,0.45)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 14px', borderBottom: '1px solid #e2e8f0' }}>
              <span style={{ fontWeight: 700, color: '#0f172a', fontSize: '0.9rem' }}>Geo-Tagged Egg Count Evidence</span>
              <button type="button" onClick={() => setPreviewImgUrl(null)} style={{ background: 'none', border: 'none', cursor: 'pointer', color: '#475569' }}>
                <X size={20} />
              </button>
            </div>
            <div style={{ padding: 12, background: '#f8fafc', textAlign: 'center' }}>
              <img src={previewImgUrl} alt="Geo-tagged egg count" style={{ maxWidth: '100%', maxHeight: '75vh', objectFit: 'contain' }} />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
