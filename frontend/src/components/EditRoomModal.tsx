import React, { useState, useEffect } from 'react';
import { createPortal } from 'react-dom';
import { X, Upload, Image as ImageIcon, Loader2, Check, Globe, Layers, Volume2, Plus, Trash2, Compass } from 'lucide-react';
import { MuseumRoom, RoomTranslation, TopicItem, RoomScene } from '../types';
import { api } from '../services/api';
import { LocalizedTabEditor } from './LocalizedTabEditor';
import { TopicManagementModal } from './TopicManagementModal';

interface EditRoomModalProps {
  room: MuseumRoom;
  onClose: () => void;
  onUpdated: (updatedRoom: MuseumRoom) => void;
}

export const EditRoomModal: React.FC<EditRoomModalProps> = ({ room, onClose, onUpdated }) => {
  const [code, setCode] = useState(room.code);
  const [name, setName] = useState(room.name);
  const [period, setPeriod] = useState(room.period || 'Tiến trình Lịch sử VN');
  const [description, setDescription] = useState(room.description || '');
  const [panoramaUrl, setPanoramaUrl] = useState(room.panoramaUrl);
  const [qrScanCount, setQrScanCount] = useState(room.qrScanCount || 0);
  const [active, setActive] = useState(room.active !== false);
  const [translations, setTranslations] = useState<Record<string, RoomTranslation>>(room.translations || {});
  const [topics, setTopics] = useState<TopicItem[]>([]);
  const [showTopicModal, setShowTopicModal] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // State quản lý Multi-Scene (nhiều góc đứng trong cùng 1 phòng)
  const [scenes, setScenes] = useState<RoomScene[]>(() =>
    Array.isArray(room.scenes) ? room.scenes : []
  );
  const [showAddSceneForm, setShowAddSceneForm] = useState(false);
  const [newSceneName, setNewSceneName] = useState('');
  const [newSceneUrl, setNewSceneUrl] = useState('');
  const [autoLinkNewScene, setAutoLinkNewScene] = useState(true);
  const [uploadingScene, setUploadingScene] = useState(false);
  const [savingScene, setSavingScene] = useState(false);
  const [deletingSceneId, setDeletingSceneId] = useState<string | null>(null);

  useEffect(() => {
    let isMounted = true;
    api.getTopics().then((data) => {
      if (isMounted) setTopics(data);
    }).catch(console.warn);
    return () => { isMounted = false; };
  }, []);

  // Lắng nghe phím Escape để đóng modal
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !loading && !uploading) {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [loading, uploading, onClose]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    try {
      setUploading(true);
      setError(null);
      const res = await api.uploadPanorama(file);
      setPanoramaUrl(res.url);
    } catch (err: any) {
      setError(err.message || 'Lỗi khi tải ảnh lên');
    } finally {
      setUploading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !panoramaUrl.trim()) {
      setError('Vui lòng nhập tên gian phòng và cung cấp ảnh Panorama 360');
      return;
    }

    try {
      setLoading(true);
      setError(null);
      // Đồng bộ kịch bản thuyết minh từ tiếng Việt hoặc bản dịch đầu tiên có nội dung
      const syncedScript = translations.vi?.narrationScript || Object.values(translations).find(t => Boolean(t.narrationScript?.trim()))?.narrationScript || '';
      // Tuyệt đối không mock: Chỉ true khi thực sự có ít nhất một ngôn ngữ chứa file âm thanh audioUrl
      const hasAudio = Object.values(translations).some(t => Boolean(t.audioUrl && t.audioUrl.trim()));

      // Đồng bộ scenes (nếu phòng đã có >= 1 scene) với tên mới chỉnh sửa và URL góc chính
      const syncedScenes =
        scenes.length > 0
          ? scenes.map((sc, idx) =>
              idx === 0
                ? {
                    ...sc,
                    panoramaUrl: panoramaUrl.trim(),
                    thumbnailUrl: sc.thumbnailUrl || panoramaUrl.trim()
                  }
                : sc
            )
          : undefined;

      const updated = await api.updateRoom(room.id, {
        code: code.trim(),
        name: name.trim(),
        period: period.trim() || 'Tiến trình Lịch sử VN',
        category: period.trim() || 'Tiến trình Lịch sử VN',
        description: description.trim(),
        panoramaUrl: panoramaUrl.trim(),
        thumbnailUrl: panoramaUrl.trim(),
        qrScanCount: Number(qrScanCount) || 0,
        active,
        translations,
        aiScript: syncedScript,
        aiVoiceEnabled: hasAudio,
        aiKnowledgePrompt: room.aiKnowledgePrompt || description.trim(),
        ...(syncedScenes ? { scenes: syncedScenes, scenesCount: syncedScenes.length } : {})
      });
      onUpdated(updated);
    } catch (err: any) {
      setError(err.message || 'Lỗi cập nhật gian phòng');
      setLoading(false);
    }
  };

  const handleClose = () => {
    if (loading || uploading || savingScene || uploadingScene) return;
    onClose();
  };

  const handleSceneFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      setUploadingScene(true);
      setError(null);
      const res = await api.uploadPanorama(file);
      setNewSceneUrl(res.url);
    } catch (err: any) {
      setError(err.message || 'Lỗi khi tải ảnh góc phụ lên');
    } finally {
      setUploadingScene(false);
    }
  };

  const handleAddSubScene = async () => {
    if (!newSceneUrl.trim()) {
      setError('Vui lòng cung cấp ảnh hoặc video 360° cho góc đứng phụ');
      return;
    }
    try {
      setSavingScene(true);
      setError(null);
      const updated = await api.addRoomScene(room.id, {
        name: newSceneName.trim() || `Khu vực ${Math.max(scenes.length, 1) + 1}`,
        panoramaUrl: newSceneUrl.trim(),
        thumbnailUrl: newSceneUrl.trim(),
        autoLinkFromMain: autoLinkNewScene
      });
      setScenes(Array.isArray(updated.scenes) ? updated.scenes : []);
      setNewSceneName('');
      setNewSceneUrl('');
      setShowAddSceneForm(false);
      onUpdated(updated);
    } catch (err: any) {
      setError(err.message || 'Lỗi thêm góc đứng mới vào phòng');
    } finally {
      setSavingScene(false);
    }
  };

  const handleDeleteSubScene = async (sceneId: string) => {
    try {
      setDeletingSceneId(sceneId);
      setError(null);
      const updated = await api.deleteRoomScene(room.id, sceneId);
      setScenes(Array.isArray(updated.scenes) ? updated.scenes : []);
      onUpdated(updated);
    } catch (err: any) {
      setError(err.message || 'Lỗi xóa góc đứng phụ');
    } finally {
      setDeletingSceneId(null);
    }
  };

  const modalContent = (
    <div
      className="modal-backdrop"
      style={{ zIndex: 2000, padding: '10px', boxSizing: 'border-box', overflowX: 'hidden', overflowY: 'auto' }}
      onClick={handleClose}
    >
      <div
        className="modal-card"
        style={{
          maxWidth: 'min(760px, calc(100vw - 20px))',
          width: '100%',
          minWidth: 0,
          maxHeight: 'calc(100dvh - 20px)',
          display: 'flex',
          flexDirection: 'column',
          boxSizing: 'border-box',
          overflow: 'hidden',
          margin: 'auto'
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h2 className="modal-title" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            Chỉnh sửa gian phòng: {room.name}
          </h2>
          <button
            type="button"
            className="modal-close-btn"
            onClick={handleClose}
            disabled={loading || uploading || savingScene || uploadingScene}
            aria-label="Đóng"
          >
            <X size={18} />
          </button>
        </div>

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0, minWidth: 0, overflow: 'hidden' }}>
          <div className="modal-body" style={{ flex: 1, minHeight: 0, minWidth: 0, overflowY: 'auto', overflowX: 'hidden', boxSizing: 'border-box' }}>
            {error && (
              <div
                style={{
                  background: 'var(--error-bg)',
                  color: 'var(--error)',
                  border: '1px solid var(--error-border)',
                  padding: '9px 12px',
                  borderRadius: 'var(--radius-sm)',
                  fontSize: 12.5,
                  marginBottom: 12
                }}
              >
                {error}
              </div>
            )}

            {/* Chọn nhanh mẫu phòng Bảo tàng Lịch sử TP.HCM */}
            <div style={{ background: 'var(--bg-subtle)', border: '1px solid var(--border-color)', borderRadius: 'var(--radius-md)', padding: '10px 12px', display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 14 }}>
              <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--accent-gold)', display: 'flex', alignItems: 'center', gap: 6 }}>
                <span>🏛️ Nạp nhanh thông tin chuẩn (Bảo tàng Lịch sử TP.HCM)</span>
              </div>
              <select
                className="form-control"
                style={{ fontSize: '12.5px', background: 'var(--bg-surface)' }}
                defaultValue=""
                onChange={(e) => {
                  const val = e.target.value;
                  if (val === 'P-01') {
                    setCode('P-01');
                    setName('Khảo cổ học Tiền - Sơ sử Việt Nam');
                    setPeriod('Tiến trình Lịch sử VN');
                    setDescription('Trưng bày các di chỉ khảo cổ học quan trọng từ Thời Đồ Đá Cũ, Đồ Đá Mới đến Thời Đại Kim Khí Đông Sơn, Sa Huỳnh và Đồng Nai.');
                  } else if (val === 'P-05') {
                    setCode('P-05');
                    setName('Triều đại Nhà Nguyễn & Mỹ thuật Cung đình');
                    setPeriod('Tiến trình Lịch sử VN');
                    setDescription('Không gian lưu giữ di sản văn hóa, trang phục hoàng gia, ấn tín cửu đỉnh và nghệ thuật pháp lam dưới triều đại nhà Nguyễn (1802 - 1945).');
                  } else if (val === 'P-09') {
                    setCode('P-09');
                    setName('Di sản Văn hóa Vương quốc Phù Nam - Óc Eo');
                    setPeriod('Văn hóa Nam Bộ & Cổ vật');
                    setDescription('Bộ sưu tập độc bản về nền văn minh Phù Nam cổ xưa thế kỷ 1 - 7 sau Công Nguyên phát hiện tại thương cảng cổ Óc Eo (An Giang) và đồng bằng Nam Bộ.');
                  } else if (val === 'P-12') {
                    setCode('P-12');
                    setName('Điêu khắc Phật giáo & Ấn Độ giáo Champa');
                    setPeriod('Văn hóa Nam Bộ & Cổ vật');
                    setDescription('Tuyển tập các kiệt tác điêu khắc sa thạch Champa từ thế kỷ 7 đến thế kỷ 13 với phong cách Mỹ Sơn, Đồng Dương và Tháp Mẫm.');
                  } else if (val === 'P-16') {
                    setCode('P-16');
                    setName('Bộ sưu tập Cổ vật Vương Hồng Sển');
                    setPeriod('Sưu tập Đặc biệt');
                    setDescription('Toàn bộ cổ vật quý hiếm do học giả nhà khảo cổ Vương Hồng Sển hiến tặng cho nhà nước năm 1996, gồm gốm men lam, đồ đồng cổ và tượng cổ.');
                  }
                }}
              >
                <option value="">-- Bấm để chọn chuyển sang phòng di sản chuẩn --</option>
                <option value="P-01">P-01: Khảo cổ học Tiền - Sơ sử Việt Nam</option>
                <option value="P-05">P-05: Triều đại Nhà Nguyễn & Mỹ thuật Cung đình</option>
                <option value="P-09">P-09: Di sản Văn hóa Vương quốc Phù Nam - Óc Eo</option>
                <option value="P-12">P-12: Điêu khắc Phật giáo & Ấn Độ giáo Champa</option>
                <option value="P-16">P-16: Bộ sưu tập Cổ vật Vương Hồng Sển</option>
              </select>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: 12 }}>
              <div className="form-group">
                <label className="form-label">Mã phòng</label>
                <input
                  type="text"
                  className="form-control"
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  required
                />
              </div>

              <div className="form-group">
                <label className="form-label">Tên gian trưng bày</label>
                <input
                  type="text"
                  className="form-control"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  required
                />
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 12 }}>
              <div className="form-group">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
                  <label className="form-label" style={{ margin: 0 }}>Chuyên đề trưng bày *</label>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setShowTopicModal(true)}
                    style={{ fontSize: '11px', padding: '2px 8px', display: 'inline-flex', alignItems: 'center', gap: 4 }}
                    title="Quản lý và thêm mới chuyên đề"
                  >
                    <Layers size={12} style={{ color: 'var(--accent-gold)' }} />
                    <span>Quản lý chuyên đề</span>
                  </button>
                </div>
                <select
                  className="form-control"
                  value={period}
                  onChange={(e) => setPeriod(e.target.value)}
                  required
                >
                  {/* Hiển thị giá trị hiện tại nếu chưa có trong danh mục */}
                  {period && !topics.some((t) => t.name === period) && (
                    <option value={period}>{period}</option>
                  )}
                  {topics.map((t) => (
                    <option key={t.id} value={t.name}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">Lượt quét QR thực</label>
                <input
                  type="number"
                  min="0"
                  className="form-control"
                  value={qrScanCount}
                  onChange={(e) => setQrScanCount(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="form-group">
              <label className="form-label">Mô tả tóm tắt</label>
              <textarea
                className="form-control"
                rows={3}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label className="form-label">Đường dẫn ảnh Panorama 360 (Equirectangular 2:1)</label>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                <input
                  type="url"
                  className="form-control"
                  value={panoramaUrl}
                  onChange={(e) => setPanoramaUrl(e.target.value)}
                  placeholder="https://... hoặc tải file bên phải"
                  style={{ flex: '1 1 200px' }}
                  required
                />
                <label className="btn btn-secondary" style={{ cursor: 'pointer', whiteSpace: 'nowrap', flexShrink: 0 }}>
                  <Upload size={14} />
                  <span>{uploading ? 'Đang tải...' : 'Tải ảnh/video mới'}</span>
                  <input
                    type="file"
                    accept="image/*,video/*"
                    style={{ display: 'none' }}
                    onChange={handleFileUpload}
                    disabled={uploading}
                  />
                </label>
              </div>
            </div>

            {panoramaUrl && (
              <div style={{ marginTop: 10, position: 'relative', height: 130, borderRadius: 'var(--radius-md)', overflow: 'hidden', border: '1px solid var(--border-color)' }}>
                {panoramaUrl.endsWith('.mp4') || panoramaUrl.endsWith('.webm') || panoramaUrl.endsWith('.mov') || panoramaUrl.includes('/video/upload/') ? (
                  <video
                    src={panoramaUrl}
                    autoPlay
                    loop
                    muted
                    playsInline
                    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                ) : (
                  <img
                    src={panoramaUrl}
                    alt="Xem trước ảnh 360"
                    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                )}
                <div style={{ position: 'absolute', bottom: 6, left: 8, background: 'rgba(0,0,0,0.7)', color: '#FFFFFF', padding: '2px 8px', borderRadius: 4, fontSize: '11px' }}>
                  {panoramaUrl.endsWith('.mp4') || panoramaUrl.endsWith('.webm') || panoramaUrl.endsWith('.mov') || panoramaUrl.includes('/video/upload/') ? 'Video Tour hiện tại' : 'Ảnh 360 hiện tại'}
                </div>
              </div>
            )}

            {/* Quản lý các điểm đứng Multi-Scene 360° trong cùng gian phòng */}
            <div style={{ marginTop: 18, borderTop: '1px solid var(--border-color)', paddingTop: 16 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Compass size={16} style={{ color: 'var(--accent-gold)', flexShrink: 0 }} />
                  <div>
                    <div style={{ fontSize: '13.5px', fontWeight: 700, color: 'var(--heading-color)' }}>
                      Các góc đứng trong phòng (Multi-Scene 360°)
                    </div>
                    <div style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                      Thêm nhiều vị trí chụp bên trong cùng 1 phòng để khách bước tới từng góc trưng bày
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => setShowAddSceneForm((prev) => !prev)}
                  style={{ display: 'inline-flex', alignItems: 'center', gap: 5, whiteSpace: 'nowrap' }}
                >
                  <Plus size={13} style={{ color: 'var(--accent-gold)' }} />
                  <span>{showAddSceneForm ? 'Đóng khung thêm' : 'Thêm góc đứng phụ'}</span>
                </button>
              </div>

              {/* Danh sách góc đứng hiện có */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {scenes.length <= 1 && (
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 10,
                      padding: '8px 12px',
                      borderRadius: 'var(--radius-sm, 6px)',
                      background: 'var(--bg-subtle)',
                      border: '1px solid var(--border-color)',
                      fontSize: 12.5
                    }}
                  >
                    <span style={{ color: 'var(--text-main)', fontWeight: 600 }}>
                      1. {scenes[0]?.name || 'Khu vực chính (Cửa vào)'}
                    </span>
                    <span style={{ fontSize: '11px', color: 'var(--accent-gold)', fontWeight: 600 }}>
                      Góc mặc định
                    </span>
                  </div>
                )}

                {scenes.length > 1 &&
                  scenes.map((sc, idx) => (
                    <div
                      key={sc.id}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 8,
                        padding: '8px 10px',
                        borderRadius: 'var(--radius-sm, 6px)',
                        background: 'var(--bg-subtle)',
                        border: '1px solid var(--border-color)',
                        flexWrap: 'wrap'
                      }}
                    >
                      <span
                        style={{
                          fontSize: 11,
                          fontWeight: 700,
                          padding: '2px 7px',
                          borderRadius: 4,
                          background: idx === 0 ? 'rgba(212, 168, 106, 0.2)' : 'var(--bg-surface)',
                          color: idx === 0 ? 'var(--accent-gold)' : 'var(--text-muted)',
                          border: '1px solid var(--border-color)',
                          flexShrink: 0
                        }}
                      >
                        #{idx + 1}
                      </span>
                      <input
                        type="text"
                        className="form-control"
                        value={sc.name}
                        onChange={(e) => {
                          const val = e.target.value;
                          setScenes((prev) =>
                            prev.map((item) => (item.id === sc.id ? { ...item, name: val } : item))
                          );
                        }}
                        style={{ flex: '1 1 180px', minWidth: 0, fontSize: 12.5, padding: '6px 10px' }}
                        placeholder="Tên góc đứng..."
                      />
                      {idx === 0 ? (
                        <span style={{ fontSize: '11px', color: 'var(--accent-gold)', fontWeight: 600, whiteSpace: 'nowrap' }}>
                          Góc chính
                        </span>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleDeleteSubScene(sc.id)}
                          disabled={deletingSceneId === sc.id}
                          style={{ color: 'var(--error, #ef4444)', borderColor: 'var(--error-border, rgba(239,68,68,0.3))', padding: '5px 9px', flexShrink: 0 }}
                          title="Xóa góc đứng phụ này"
                        >
                          {deletingSceneId === sc.id ? <Loader2 size={13} className="spin" /> : <Trash2 size={13} />}
                        </button>
                      )}
                    </div>
                  ))}
              </div>

              {/* Form inline thêm góc đứng phụ mới */}
              {showAddSceneForm && (
                <div
                  style={{
                    marginTop: 10,
                    padding: '12px',
                    borderRadius: 'var(--radius-md, 8px)',
                    background: 'var(--bg-subtle)',
                    border: '1px solid var(--accent-gold)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10
                  }}
                >
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label" style={{ fontSize: 12 }}>Tên góc đứng mới</label>
                    <input
                      type="text"
                      className="form-control"
                      value={newSceneName}
                      onChange={(e) => setNewSceneName(e.target.value)}
                      placeholder="VD: Khu vực phía trong, Tủ hiện vật gốm..."
                      style={{ fontSize: 12.5 }}
                    />
                  </div>

                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label" style={{ fontSize: 12 }}>Ảnh Panorama 360° cho góc đứng mới *</label>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                      <input
                        type="url"
                        className="form-control"
                        value={newSceneUrl}
                        onChange={(e) => setNewSceneUrl(e.target.value)}
                        placeholder="Dán URL hoặc tải ảnh 360° lên..."
                        style={{ flex: '1 1 180px', minWidth: 0, fontSize: 12.5 }}
                      />
                      <label className="btn btn-secondary btn-sm" style={{ cursor: uploadingScene ? 'wait' : 'pointer', whiteSpace: 'nowrap', flexShrink: 0 }}>
                        <Upload size={13} />
                        <span>{uploadingScene ? 'Đang tải...' : 'Tải ảnh'}</span>
                        <input
                          type="file"
                          accept="image/*,video/*"
                          style={{ display: 'none' }}
                          onChange={handleSceneFileUpload}
                          disabled={uploadingScene}
                        />
                      </label>
                    </div>
                  </div>

                  <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 12, color: 'var(--text-main)', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={autoLinkNewScene}
                      onChange={(e) => setAutoLinkNewScene(e.target.checked)}
                      style={{ marginTop: 2 }}
                    />
                    <span>Tự động gắn mũi tên đi lại 2 chiều với góc chính (chỉnh vị trí chi tiết trong Studio 360°)</span>
                  </label>

                  <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => setShowAddSceneForm(false)}
                      disabled={savingScene}
                    >
                      Đóng
                    </button>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={handleAddSubScene}
                      disabled={savingScene || uploadingScene || !newSceneUrl.trim()}
                      style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
                    >
                      {savingScene ? <Loader2 size={13} className="spin" /> : <Plus size={13} />}
                      <span>Lưu góc đứng vào phòng</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Chỉ dẫn sang tính năng Thuyết minh chuyên biệt */}
            <div style={{ marginTop: 20, borderTop: '1px solid var(--border-color)', paddingTop: 16 }}>
              <div style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                background: 'var(--bg-subtle)',
                padding: '14px 18px',
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--border-color)',
                gap: 12
              }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                  <div style={{
                    width: 36,
                    height: 36,
                    borderRadius: 8,
                    background: 'rgba(212, 168, 106, 0.12)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: 'var(--accent-gold)',
                    flexShrink: 0
                  }}>
                    <Volume2 size={18} />
                  </div>
                  <div>
                    <div style={{ fontSize: '13.5px', fontWeight: 700, color: 'var(--heading-color)' }}>
                      Quản trị Thuyết minh & Voice AI đa ngôn ngữ
                    </div>
                    <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: 2, lineHeight: 1.5 }}>
                      Để tạo, biên tập lời đọc và sinh Voice AI đa ngôn ngữ (Tiếng Việt, English, Français...), vui lòng sử dụng nút <strong>"Thuyết minh"</strong> ngoài danh sách gian phòng.
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="modal-footer" style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleClose}
              disabled={loading}
            >
              <span>Hủy</span>
            </button>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || uploading}
              style={{ display: 'flex', alignItems: 'center', gap: 6 }}
            >
              {loading ? <Loader2 size={14} className="spin" /> : <Check size={14} />}
              <span>Lưu thay đổi vào Database</span>
            </button>
          </div>
        </form>
      </div>

      {/* Modal Quản trị Chuyên đề trưng bày */}
      <TopicManagementModal
        isOpen={showTopicModal}
        onClose={() => setShowTopicModal(false)}
        onTopicCreated={(newT) => {
          setPeriod(newT.name);
          setTopics((prev) => [...prev, newT]);
        }}
        onTopicsUpdated={setTopics}
      />
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(modalContent, document.body) : modalContent;
};
