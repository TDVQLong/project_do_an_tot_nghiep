let currentDoc = null;
let currentZoom = 1.0;
let activePointData = null;
let lastInspectRequest = null;
let selectedUploadFile = null;
let interactMode = 'click'; // 'click' | 'region'
let isRawJsonVisible = false;

const CATEGORY_LABELS = {
  chart: { text: 'BIỂU ĐỒ (CHART)', badgeClass: 'bg-primary' },
  map: { text: 'BẢN ĐỒ (MAP)', badgeClass: 'bg-success' },
  image: { text: 'HÌNH ẢNH / SƠ ĐỒ', badgeClass: 'bg-info text-dark' },
};

const MODE_LABELS = {
  element: 'Chọn khung Box',
  point: 'Chấm điểm (x, y)',
  region: 'Khoanh vùng tự do',
};

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function renderSafeMarkdown(text) {
  if (window.marked && typeof window.marked.parse === 'function') {
    return window.marked.parse(text || '');
  }
  return escapeHtml(text || '').replace(/\n/g, '<br>');
}

function showUploadModal() {
  document.getElementById('uploadModal').style.display = 'flex';
}

function hideUploadModal() {
  if (currentDoc) {
    document.getElementById('uploadModal').style.display = 'none';
  }
}

function onFileChosen(input) {
  if (input.files && input.files[0]) {
    selectedUploadFile = input.files[0];
    document.getElementById('uploadFileNameLabel').innerText =
      selectedUploadFile.name + ' (' + (selectedUploadFile.size / 1024).toFixed(1) + ' KB)';
    document.getElementById('btnUploadSubmit').disabled = false;
  }
}

function setInteractMode(mode) {
  interactMode = mode === 'region' ? 'region' : 'click';
  const scrollArea = document.getElementById('docScrollArea');
  const btnClick = document.getElementById('btnModeClick');
  const btnRegion = document.getElementById('btnModeRegion');

  if (interactMode === 'region') {
    scrollArea.classList.add('region-select-mode');
    btnRegion.className = 'btn btn-warning text-dark fw-bold';
    btnClick.className = 'btn btn-outline-primary';
  } else {
    scrollArea.classList.remove('region-select-mode');
    btnClick.className = 'btn btn-primary';
    btnRegion.className = 'btn btn-outline-primary';
  }
}

async function submitDocumentUpload() {
  if (!selectedUploadFile) return;

  const btn = document.getElementById('btnUploadSubmit');
  const selectedModel = document.getElementById('modalModelSelect').value;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span> Đang phân tích bố cục qua VLM...';

  const formData = new FormData();
  formData.append('file', selectedUploadFile);
  if (selectedModel) formData.append('model_name', selectedModel);

  try {
    const res = await fetch('/api/upload-document', { method: 'POST', body: formData });
    const data = await res.json();
    btn.disabled = false;
    btn.innerHTML = '<i class="fa-solid fa-play me-2"></i>BẮT ĐẦU PHÂN TÍCH & TẠO LỚP TƯƠNG TÁC';

    if (!data.success) {
      alert('Lỗi phân tích tài liệu: ' + (data.error || 'Không xác định'));
      return;
    }

    currentDoc = data;
    activePointData = null;
    lastInspectRequest = null;
    const badgeLabel = selectedModel ? selectedModel.split('/').pop() : 'Primary (.env)';
    document.getElementById('activeModelBadge').innerHTML =
      `<i class="fa-solid fa-brain me-1"></i>Primary VLM: ${escapeHtml(badgeLabel)}`;
    document.getElementById('uploadModal').style.display = 'none';
    switchOverviewMode();
    renderDocumentView(data);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = 'Thử lại';
    alert('Lỗi kết nối máy chủ: ' + err);
  }
}

function clearSelectionMarkers() {
  document.querySelectorAll('.step-box').forEach((b) => b.classList.remove('active'));
  document.querySelectorAll('.click-pin, .active-region-box, .selection-marquee, .context-highlight-box').forEach((el) => el.remove());
}

function showContextHighlight(pageNum, box2d) {
  document.querySelectorAll('.context-highlight-box').forEach((el) => el.remove());
  if (!Array.isArray(box2d) || box2d.length !== 4) return;
  const pageCard = document.getElementById(`pageCard_${pageNum}`);
  if (!pageCard) return;

  const [ymin, xmin, ymax, xmax] = box2d;
  const hl = document.createElement('div');
  hl.className = 'context-highlight-box';
  hl.style.top = `${ymin / 10.0}%`;
  hl.style.left = `${xmin / 10.0}%`;
  hl.style.width = `${Math.max(2, (xmax - xmin) / 10.0)}%`;
  hl.style.height = `${Math.max(1.5, (ymax - ymin) / 10.0)}%`;
  pageCard.appendChild(hl);
}

function clearContextHighlight() {
  document.querySelectorAll('.context-highlight-box').forEach((el) => el.remove());
}

function attachRegionDragHandlers(pageCard, pageNum) {
  let dragStart = null;
  let marquee = null;

  pageCard.addEventListener('mousedown', (e) => {
    if (interactMode !== 'region' || e.button !== 0) return;
    e.preventDefault();
    const rect = pageCard.getBoundingClientRect();
    dragStart = {
      x: Math.max(0, Math.min(rect.width, e.clientX - rect.left)),
      y: Math.max(0, Math.min(rect.height, e.clientY - rect.top)),
      rect,
    };

    document.querySelectorAll('.selection-marquee').forEach((el) => el.remove());
    marquee = document.createElement('div');
    marquee.className = 'selection-marquee';
    marquee.style.left = `${dragStart.x}px`;
    marquee.style.top = `${dragStart.y}px`;
    marquee.style.width = '0px';
    marquee.style.height = '0px';
    pageCard.appendChild(marquee);
  });

  pageCard.addEventListener('mousemove', (e) => {
    if (!dragStart || !marquee) return;
    const rect = pageCard.getBoundingClientRect();
    const curX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const curY = Math.max(0, Math.min(rect.height, e.clientY - rect.top));

    const left = Math.min(dragStart.x, curX);
    const top = Math.min(dragStart.y, curY);
    const width = Math.abs(curX - dragStart.x);
    const height = Math.abs(curY - dragStart.y);

    marquee.style.left = `${left}px`;
    marquee.style.top = `${top}px`;
    marquee.style.width = `${width}px`;
    marquee.style.height = `${height}px`;
  });

  window.addEventListener('mouseup', (e) => {
    if (!dragStart || !marquee) return;
    const rect = pageCard.getBoundingClientRect();
    const endX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const endY = Math.max(0, Math.min(rect.height, e.clientY - rect.top));

    const left = Math.min(dragStart.x, endX);
    const top = Math.min(dragStart.y, endY);
    const width = Math.abs(endX - dragStart.x);
    const height = Math.abs(endY - dragStart.y);

    marquee.remove();
    marquee = null;
    dragStart = null;

    if (width < 12 || height < 12) return;

    clearSelectionMarkers();
    const xmin = Math.round((left / rect.width) * 1000);
    const ymin = Math.round((top / rect.height) * 1000);
    const xmax = Math.round(((left + width) / rect.width) * 1000);
    const ymax = Math.round(((top + height) / rect.height) * 1000);

    const activeBox = document.createElement('div');
    activeBox.className = 'active-region-box';
    activeBox.style.left = `${(xmin / 10).toFixed(2)}%`;
    activeBox.style.top = `${(ymin / 10).toFixed(2)}%`;
    activeBox.style.width = `${((xmax - xmin) / 10).toFixed(2)}%`;
    activeBox.style.height = `${((ymax - ymin) / 10).toFixed(2)}%`;
    pageCard.appendChild(activeBox);

    inspectVisualPayload({
      pageNum,
      regionBox: [ymin, xmin, ymax, xmax],
      interactionMode: 'region',
      elemTitle: `Vùng khoanh chọn (Trang ${pageNum})`,
    });
  });
}

function renderDocumentView(doc) {
  document.getElementById('emptyDocPlaceholder').style.display = 'none';
  document.getElementById('docStatsBadge').innerText = `${doc.filename} (${doc.total_pages} trang)`;

  const pillsContainer = document.getElementById('pagesNavPills');
  pillsContainer.innerHTML = '';
  doc.pages.forEach((p) => {
    const btn = document.createElement('button');
    btn.className = `btn btn-sm ${p.elements_count > 0 ? 'btn-primary' : 'btn-outline-secondary'}`;
    btn.innerHTML = `Trang ${p.page_num} ${p.elements_count > 0 ? `(${p.elements_count})` : ''}`;
    btn.onclick = () => scrollToPage(p.page_num);
    pillsContainer.appendChild(btn);
  });

  const scrollArea = document.getElementById('docScrollArea');
  scrollArea.innerHTML = '';

  doc.pages.forEach((p) => {
    const pageCard = document.createElement('div');
    pageCard.className = 'page-card';
    pageCard.id = `pageCard_${p.page_num}`;
    pageCard.style.width = `${780 * currentZoom}px`;

    const pageTag = document.createElement('div');
    pageTag.className = 'page-header-tag';
    pageTag.innerHTML = `<i class="fa-regular fa-file me-1"></i>Trang ${p.page_num} / ${doc.total_pages}`;
    pageCard.appendChild(pageTag);

    const img = document.createElement('img');
    img.className = 'page-img';
    img.src = `/api/document/${doc.doc_id}/page/${p.page_num}/image`;
    img.alt = `Trang ${p.page_num}`;
    img.draggable = false;
    pageCard.appendChild(img);

    // Allow direct point-click on single-image pages that have no detected boxes
    pageCard.addEventListener('click', (e) => {
      if (interactMode !== 'click') return;
      if (p.has_text_layer && p.elements_count > 0) return;
      if (p.has_text_layer && p.elements_count === 0) return;
      onFreeformClicked(e, p.page_num, pageCard, null);
    });

    attachRegionDragHandlers(pageCard, p.page_num);

    if (p.elements && p.elements.length > 0) {
      p.elements.forEach((elem, eIdx) => {
        const box = elem.box_2d || [0, 0, 0, 0];
        const ymin = box[0] / 10.0;
        const xmin = box[1] / 10.0;
        const ymax = box[2] / 10.0;
        const xmax = box[3] / 10.0;
        const domId = elem.id || `${p.page_num}_${eIdx}`;

        if (elem.type === 'box') {
          const stepBox = document.createElement('div');
          stepBox.className = 'step-box';
          stepBox.id = `box_${domId}`;
          stepBox.style.top = `${ymin}%`;
          stepBox.style.left = `${xmin}%`;
          stepBox.style.width = `${Math.max(4, xmax - xmin)}%`;
          stepBox.style.height = `${Math.max(3, ymax - ymin)}%`;
          stepBox.title = elem.title || 'Bấm để phân tích chi tiết';

          stepBox.onclick = (e) => {
            if (interactMode !== 'click') return;
            e.stopPropagation();
            onBoxClicked(elem, p.page_num, stepBox);
          };
          pageCard.appendChild(stepBox);
        } else {
          const freeBox = document.createElement('div');
          freeBox.className = 'freeform-box';
          freeBox.id = `box_${domId}`;
          freeBox.style.top = `${ymin}%`;
          freeBox.style.left = `${xmin}%`;
          freeBox.style.width = `${Math.max(4, xmax - xmin)}%`;
          freeBox.style.height = `${Math.max(3, ymax - ymin)}%`;
          freeBox.title = elem.title || 'Chấm điểm để phân tích vùng bản đồ/hình ảnh';

          freeBox.onclick = (e) => {
            if (interactMode !== 'click') return;
            e.stopPropagation();
            onFreeformClicked(e, p.page_num, pageCard, elem);
          };
          pageCard.appendChild(freeBox);
        }
      });
    }

    scrollArea.appendChild(pageCard);
  });

  renderOverviewPanel(doc);
}

function scrollToPage(pageNum) {
  const target = document.getElementById(`pageCard_${pageNum}`);
  if (target) {
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function scrollToBox(boxId) {
  const box = document.getElementById(boxId);
  if (box) {
    box.scrollIntoView({ behavior: 'smooth', block: 'center' });
    box.classList.add('active');
    setTimeout(() => box.classList.remove('active'), 2200);
  }
}

function onBoxClicked(elem, pageNum, stepBox) {
  clearSelectionMarkers();
  stepBox.classList.add('active');

  const box = elem.box_2d || [0, 0, 0, 0];
  const cx = (box[1] + box[3]) / 20.0;
  const cy = (box[0] + box[2]) / 20.0;

  inspectVisualPayload({
    pageNum,
    clickX: cx,
    clickY: cy,
    elemId: elem.id,
    elemTitle: elem.title,
    visualCategory: elem.visual_category || null,
    interactionMode: 'element',
  });
}

function onFreeformClicked(e, pageNum, pageCard, elem) {
  clearSelectionMarkers();
  const rect = pageCard.getBoundingClientRect();
  const clickX_pct = ((e.clientX - rect.left) / rect.width) * 100.0;
  const clickY_pct = ((e.clientY - rect.top) / rect.height) * 100.0;

  const pin = document.createElement('div');
  pin.className = 'click-pin';
  pin.style.left = `${clickX_pct}%`;
  pin.style.top = `${clickY_pct}%`;
  pageCard.appendChild(pin);

  inspectVisualPayload({
    pageNum,
    clickX: clickX_pct,
    clickY: clickY_pct,
    elemId: elem ? elem.id : null,
    elemTitle: elem ? elem.title : `Điểm chọn (Trang ${pageNum})`,
    visualCategory: elem ? elem.visual_category || null : null,
    interactionMode: 'point',
  });
}

// Backward-compatible signature kept intact
async function inspectElementOrPoint(pageNum, clickX, clickY, elemId, elemTitle) {
  return inspectVisualPayload({
    pageNum,
    clickX,
    clickY,
    elemId,
    elemTitle,
  });
}

async function reanalyzeActiveRegion() {
  if (!lastInspectRequest) return;
  return inspectVisualPayload(lastInspectRequest);
}

async function inspectVisualPayload(params) {
  if (!currentDoc) return;
  lastInspectRequest = { ...params };

  const spinner = document.getElementById('contextSpinner');
  spinner.style.display = 'flex';
  document.getElementById('overviewView').style.display = 'none';
  document.getElementById('detailView').style.display = 'block';
  document.getElementById('btnResetOverview').style.display = 'inline-block';
  document.getElementById('btnToggleJson').style.display = 'inline-block';
  document.getElementById('btnReanalyzeRegion').style.display = 'inline-block';
  document.getElementById('contextStatusText').innerText = `Đang phân tích: ${params.elemTitle || 'Vùng đã chọn'}...`;

  const optionalQuery = document.getElementById('optionalQueryInput').value.trim();
  const categoryOverride = document.getElementById('categoryOverrideSelect').value;
  const effectiveCategory = categoryOverride || params.visualCategory || '';

  const formData = new FormData();
  formData.append('doc_id', currentDoc.doc_id);
  formData.append('page_num', params.pageNum);
  if (params.clickX !== undefined && params.clickX !== null) formData.append('click_x', params.clickX);
  if (params.clickY !== undefined && params.clickY !== null) formData.append('click_y', params.clickY);
  if (params.regionBox) formData.append('region_box', JSON.stringify(params.regionBox));
  if (params.elemId) formData.append('element_id', params.elemId);
  if (params.elemTitle) formData.append('element_title', params.elemTitle);
  if (effectiveCategory) formData.append('visual_category', effectiveCategory);
  if (params.interactionMode) formData.append('interaction_mode', params.interactionMode);
  if (optionalQuery) formData.append('user_query', optionalQuery);
  formData.append('model_name', document.getElementById('modalModelSelect').value);

  try {
    const res = await fetch('/api/inspect-point', { method: 'POST', body: formData });
    const data = await res.json();
    spinner.style.display = 'none';

    if (!data.success) {
      alert('Lỗi phân tích: ' + (data.error || 'Không xác định'));
      return;
    }

    activePointData = data;
    renderPointDetail(data);
  } catch (err) {
    spinner.style.display = 'none';
    alert('Lỗi kết nối khi phân tích: ' + err);
  }
}

function renderPointDetail(data) {
  const analysis = data.analysis || (data.result && data.result.structured_analysis) || {};
  const region = data.selected_region || {};
  const context = data.surrounding_context || {};
  const extra = analysis.raw_or_structured || {};

  const category = analysis.visual_category || region.visual_category || 'image';
  const catStyle = CATEGORY_LABELS[category] || CATEGORY_LABELS.image;

  // Header badges & metadata
  const catBadge = document.getElementById('categoryBadge');
  catBadge.className = `badge px-2 py-1 ${catStyle.badgeClass}`;
  catBadge.innerText = catStyle.text;

  const modeBadge = document.getElementById('modeBadge');
  modeBadge.innerText = MODE_LABELS[region.mode] || 'Tương tác';

  const subTypeBadge = document.getElementById('subTypeBadge');
  const subTypeText = analysis.chart_type || analysis.map_type || extra.chart_type || extra.map_type || '';
  if (subTypeText) {
    subTypeBadge.style.display = 'inline-block';
    subTypeBadge.innerText = subTypeText;
  } else {
    subTypeBadge.style.display = 'none';
  }

  const titleText = (data.result && data.result.title) || 'Vùng trực quan được chọn';
  document.getElementById('contextStatusText').innerText = titleText;
  document.getElementById('pointCoords').innerText = `Trang ${data.page_num}`;
  document.getElementById('detailThumb').src = region.crop_image_data || data.patch_b64 || '';
  document.getElementById('detailTitle').innerText = titleText;

  const metaParts = [MODE_LABELS[region.mode] || 'Chọn vùng'];
  if (region.bbox_pct) {
    metaParts.push(
      `Vùng (${region.bbox_pct.left}%, ${region.bbox_pct.top}%, ${region.bbox_pct.width}%×${region.bbox_pct.height}%)`
    );
  } else if (Array.isArray(region.bbox_norm)) {
    metaParts.push(`Tọa độ chuẩn [${region.bbox_norm.join(', ')}]`);
  }
  if (region.relative_click_coords) {
    metaParts.push(`Điểm trong ảnh (${region.relative_click_coords.x}%, ${region.relative_click_coords.y}%)`);
  }
  document.getElementById('detailRegionMeta').innerText = metaParts.join(' • ');

  // User Query Answer (if user supplied optional question)
  const uqBlock = document.getElementById('blockUserQueryAnswer');
  if (analysis.user_query_answer) {
    uqBlock.style.display = 'block';
    document.getElementById('userQueryAnswerContent').innerHTML = renderSafeMarkdown(analysis.user_query_answer);
  } else {
    uqBlock.style.display = 'none';
  }

  // BLOCK 1: TỔNG QUAN NỘI DUNG + CHÚ GIẢI / THANG ĐO
  document.getElementById('overviewContent').innerHTML = renderSafeMarkdown(
    analysis.overview || (data.result && data.result.summary) || 'Chưa có thông tin tổng quan.'
  );
  const legendScale = analysis.legend_and_scale || extra.legend_and_scale || '';
  const legendBox = document.getElementById('legendScaleBox');
  if (legendScale) {
    legendBox.style.display = 'block';
    document.getElementById('legendScaleContent').innerText = legendScale;
  } else {
    legendBox.style.display = 'none';
  }

  // BLOCK 2: CAO NHẤT / TỐT NHẤT & THẤP NHẤT / KÉM NHẤT
  const extremesBlock = document.getElementById('blockExtremes');
  const extremes = analysis.extremes;
  const hasMax = extremes && extremes.highest_or_best;
  const hasMin = extremes && extremes.lowest_or_worst;
  const trendText =
    analysis.trend_or_distribution || extra.trend_and_comparison || extra.spatial_distribution || '';

  if (hasMax || hasMin || trendText) {
    extremesBlock.style.display = 'block';
    const maxCard = document.getElementById('extremeMaxCard');
    const minCard = document.getElementById('extremeMinCard');

    if (hasMax) {
      maxCard.style.display = 'block';
      document.getElementById('extremeMaxTarget').innerText = extremes.highest_or_best.target || '-';
      document.getElementById('extremeMaxValue').innerText = extremes.highest_or_best.value || '';
      document.getElementById('extremeMaxNote').innerText = extremes.highest_or_best.reason_or_note || '';
    } else {
      maxCard.style.display = 'none';
    }

    if (hasMin) {
      minCard.style.display = 'block';
      document.getElementById('extremeMinTarget').innerText = extremes.lowest_or_worst.target || '-';
      document.getElementById('extremeMinValue').innerText = extremes.lowest_or_worst.value || '';
      document.getElementById('extremeMinNote').innerText = extremes.lowest_or_worst.reason_or_note || '';
    } else {
      minCard.style.display = 'none';
    }

    const trendEl = document.getElementById('trendContent');
    if (trendText) {
      trendEl.style.display = 'block';
      trendEl.innerHTML = `<b>${category === 'map' ? 'Phân bố không gian' : 'Xu hướng & So sánh'}:</b> ${escapeHtml(trendText)}`;
    } else {
      trendEl.style.display = 'none';
    }
  } else {
    extremesBlock.style.display = 'none';
  }

  // BLOCK 3: LÝ GIẢI "TẠI SAO?" + NGỮ CẢNH VĂN BẢN ĐỐI CHIẾU
  document.getElementById('whyContent').innerHTML = renderSafeMarkdown(
    analysis.why_explanation || 'Văn bản không đề cập trực tiếp nguyên nhân cho kết quả này.'
  );

  const ctxContent = document.getElementById('surroundingContextContent');
  ctxContent.innerHTML = '';
  const contextBlocks = Array.isArray(context.context_blocks) ? context.context_blocks : [];
  const ctxPageNum = context.page_num || data.page_num;

  if (contextBlocks.length > 0) {
    const roleMeta = {
      caption: { label: 'Caption', cls: 'bg-primary-subtle text-primary' },
      causal_or_reference: { label: 'Dẫn chiếu / Lý giải', cls: 'bg-warning-subtle text-warning-emphasis' },
      nearby_paragraph: { label: 'Đoạn lân cận', cls: 'bg-secondary-subtle text-dark' },
    };
    contextBlocks.forEach((blk) => {
      const meta = roleMeta[blk.role] || roleMeta.nearby_paragraph;
      const itemDiv = document.createElement('div');
      itemDiv.className = 'context-quote-item';
      const hasBox = Array.isArray(blk.box_2d) && blk.box_2d.length === 4;
      if (hasBox) {
        itemDiv.setAttribute('data-has-box', 'true');
        itemDiv.title = 'Di chuột để đối chiếu vị trí đoạn văn bản trên trang';
        itemDiv.addEventListener('mouseenter', () => showContextHighlight(ctxPageNum, blk.box_2d));
        itemDiv.addEventListener('mouseleave', () => clearContextHighlight());
      }
      itemDiv.innerHTML = `<span class="badge ${meta.cls} me-1">${meta.label}</span>"${escapeHtml(blk.text)}"`;
      ctxContent.appendChild(itemDiv);
    });
  } else {
    const fallbackParts = [];
    if (context.caption) {
      fallbackParts.push(
        `<div class="context-quote-item"><span class="badge bg-primary-subtle text-primary me-1">Caption</span>"${escapeHtml(context.caption)}"</div>`
      );
    }
    if (Array.isArray(context.nearby_paragraphs) && context.nearby_paragraphs.length > 0) {
      context.nearby_paragraphs.forEach((para, idx) => {
        fallbackParts.push(
          `<div class="context-quote-item"><span class="badge bg-secondary-subtle text-dark me-1">Đoạn #${idx + 1}</span>"${escapeHtml(para)}"</div>`
        );
      });
    }
    if (fallbackParts.length === 0) {
      const warnMsg =
        context.warning ||
        'Không tìm thấy đoạn văn bản đi kèm (ảnh đơn lẻ hoặc PDF scan không có lớp văn bản).';
      fallbackParts.push(
        `<div class="text-warning-emphasis"><i class="fa-solid fa-triangle-exclamation me-1"></i>${escapeHtml(warnMsg)}</div>`
      );
    }
    ctxContent.innerHTML = fallbackParts.join('');
  }

  // BLOCK 4: THÔNG TIN HÌNH ẢNH / BIỂU ĐỒ / BẢN ĐỒ MANG LẠI
  const valueTitleMap = {
    chart: '4. Thông tin biểu đồ mang lại cho văn bản',
    map: '4. Thông tin bản đồ mang lại cho văn bản',
    image: '4. Thông tin hình ảnh / sơ đồ mang lại cho văn bản',
  };
  document.getElementById('valueAddedTitle').innerHTML =
    `<i class="fa-solid fa-gem me-1"></i>${valueTitleMap[category] || valueTitleMap.image}`;

  document.getElementById('valueAddedContent').innerHTML = renderSafeMarkdown(
    analysis.value_added || extra.information_conveyed || 'Hình ảnh trực quan hóa thông tin bổ trợ cho nội dung tài liệu.'
  );

  const keyDetails =
    Array.isArray(analysis.key_details) && analysis.key_details.length > 0
      ? analysis.key_details
      : Array.isArray(extra.key_details)
        ? extra.key_details
        : [];
  const keyDetailsEl = document.getElementById('keyDetailsList');
  if (keyDetails.length > 0) {
    keyDetailsEl.style.display = 'block';
    keyDetailsEl.innerHTML = keyDetails.map((item) => `<li>${escapeHtml(item)}</li>`).join('');
  } else {
    keyDetailsEl.style.display = 'none';
    keyDetailsEl.innerHTML = '';
  }

  // EXTRACTED TABLE (MARKDOWN)
  const tableWrapper = document.getElementById('detailTableWrapper');
  const tableContainer = document.getElementById('detailTableContainer');
  if (data.result && data.result.table_markdown && data.result.table_markdown.trim()) {
    tableWrapper.style.display = 'block';
    tableContainer.innerHTML = renderSafeMarkdown(data.result.table_markdown);
  } else {
    tableWrapper.style.display = 'none';
    tableContainer.innerHTML = '';
  }

  // RAW JSON CONTENT (omit lengthy base64 image strings for clean technical presentation)
  const regionForJson = data.selected_region ? { ...data.selected_region } : {};
  if (regionForJson.crop_image_data) {
    regionForJson.crop_image_data = '[base64_image_omitted]';
  }
  const cleanJson = {
    selected_region: regionForJson,
    surrounding_context: data.surrounding_context,
    analysis: data.analysis,
  };
  document.getElementById('rawJsonPre').textContent = JSON.stringify(cleanJson, null, 2);
  document.getElementById('rawJsonContainer').style.display = isRawJsonVisible ? 'block' : 'none';

  // Reset follow-up Q&A box
  document.getElementById('askInput').value = '';
  document.getElementById('askAnswerBox').style.display = 'none';
}

function toggleRawJson() {
  isRawJsonVisible = !isRawJsonVisible;
  const container = document.getElementById('rawJsonContainer');
  const btn = document.getElementById('btnToggleJson');
  container.style.display = isRawJsonVisible ? 'block' : 'none';
  if (isRawJsonVisible) {
    btn.className = 'btn btn-sm btn-dark';
    container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } else {
    btn.className = 'btn btn-sm btn-outline-dark';
  }
}

async function copyRawJson() {
  const text = document.getElementById('rawJsonPre').textContent || '';
  const btn = document.getElementById('btnCopyJson');
  try {
    await navigator.clipboard.writeText(text);
    btn.innerHTML = '<i class="fa-solid fa-check me-1"></i>Đã copy';
    setTimeout(() => {
      btn.innerHTML = '<i class="fa-regular fa-copy me-1"></i>Copy';
    }, 1500);
  } catch (err) {
    alert('Không thể copy tự động: ' + err);
  }
}

function renderOverviewPanel(doc) {
  document.getElementById('infoFileName').innerText = doc.filename;
  document.getElementById('infoTotalPages').innerText = `${doc.total_pages} trang`;
  document.getElementById('infoTotalElements').innerText = `${doc.total_elements} đối tượng`;
  document.getElementById('infoTextLayer').innerHTML = doc.has_text_layer
    ? '<span class="badge bg-success-subtle text-success border">Có text layer</span>'
    : '<span class="badge bg-warning-subtle text-warning-emphasis border">Không có text layer (Ảnh/Scan)</span>';

  const warnBox = document.getElementById('docWarningsBox');
  if (Array.isArray(doc.warnings) && doc.warnings.length > 0) {
    warnBox.style.display = 'block';
    warnBox.innerHTML =
      '<b><i class="fa-solid fa-triangle-exclamation me-1"></i>Lưu ý tài liệu:</b><br>' +
      doc.warnings.map((w) => escapeHtml(w)).join('<br>');
  } else {
    warnBox.style.display = 'none';
  }

  const container = document.getElementById('elementsList');
  container.innerHTML = '';

  let hasElem = false;
  doc.pages.forEach((p) => {
    if (p.elements && p.elements.length > 0) {
      hasElem = true;
      p.elements.forEach((elem, eIdx) => {
        const item = document.createElement('div');
        item.className = 'card border p-2 rounded-2';
        item.style.cursor = 'pointer';
        const boxId = `box_${elem.id || `${p.page_num}_${eIdx}`}`;
        const vCat = elem.visual_category || 'image';
        const catMeta = CATEGORY_LABELS[vCat] || CATEGORY_LABELS.image;
        item.innerHTML = `
          <div class="d-flex justify-content-between align-items-center">
            <span class="badge bg-secondary small">Trang ${p.page_num}</span>
            <span class="badge ${catMeta.badgeClass} text-uppercase">${escapeHtml(elem.label || vCat)}</span>
          </div>
          <div class="fw-bold small text-dark mt-1">${escapeHtml(elem.title || 'Thành phần trực quan')}</div>
          <div class="text-muted" style="font-size: 0.75rem;">${escapeHtml(elem.description || 'Bấm để di chuyển tới vị trí trên trang')}</div>
        `;
        item.onclick = () => scrollToBox(boxId);
        container.appendChild(item);
      });
    }
  });

  if (!hasElem) {
    container.innerHTML =
      '<div class="alert alert-info small mb-0">Chưa phát hiện khung tự động. Bạn có thể bật <b>Khoanh vùng</b> ở thanh công cụ bên trái để chọn bất kỳ biểu đồ/hình ảnh nào.</div>';
  }
}

function switchOverviewMode() {
  document.getElementById('overviewView').style.display = 'block';
  document.getElementById('detailView').style.display = 'none';
  document.getElementById('btnResetOverview').style.display = 'none';
  document.getElementById('btnToggleJson').style.display = 'none';
  document.getElementById('btnReanalyzeRegion').style.display = 'none';
  document.getElementById('contextStatusText').innerText = 'Chế độ Tổng quan tài liệu';
  clearSelectionMarkers();
}

async function askPointQuestion() {
  const q = document.getElementById('askInput').value.trim();
  if (!q || !activePointData || !currentDoc) return;

  const box = document.getElementById('askAnswerBox');
  box.style.display = 'block';
  box.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Đang trả lời...';

  const formData = new FormData();
  formData.append('doc_id', currentDoc.doc_id);
  formData.append('page_num', activePointData.page_num);
  formData.append('point_title', (activePointData.result && activePointData.result.title) || '');
  formData.append('question', q);
  formData.append('model_name', document.getElementById('modalModelSelect').value);

  try {
    const res = await fetch('/api/ask-point', { method: 'POST', body: formData });
    const d = await res.json();
    if (d.success) {
      box.innerHTML = `<b>AI Trả lời:</b>\n${escapeHtml(d.answer)}`;
    } else {
      box.innerHTML = `<span class="text-danger">Lỗi: ${escapeHtml(d.error)}</span>`;
    }
  } catch (err) {
    box.innerHTML = `<span class="text-danger">Lỗi kết nối: ${escapeHtml(err)}</span>`;
  }
}

function changeZoom(delta) {
  currentZoom = Math.max(0.6, Math.min(1.8, currentZoom + delta));
  applyZoom();
}

function resetZoom() {
  currentZoom = 1.0;
  applyZoom();
}

function applyZoom() {
  document.getElementById('zoomText').innerText = Math.round(currentZoom * 100) + '%';
  document.querySelectorAll('.page-card').forEach((c) => {
    c.style.width = `${780 * currentZoom}px`;
  });
}

window.onload = () => {
  const optInput = document.getElementById('optionalQueryInput');
  if (optInput) {
    optInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && lastInspectRequest) {
        e.preventDefault();
        reanalyzeActiveRegion();
      }
    });
  }
  const askInput = document.getElementById('askInput');
  if (askInput) {
    askInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        askPointQuestion();
      }
    });
  }
  showUploadModal();
};
