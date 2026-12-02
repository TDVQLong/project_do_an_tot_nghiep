let currentDoc = null;
let currentZoom = 1.0;
let activePointData = null;
let selectedUploadFile = null;

function renderSafeMarkdown(text) {
  if (window.marked && typeof window.marked.parse === 'function') {
    return window.marked.parse(text || '');
  }
  return (text || '').replace(/\n/g, '<br>');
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

async function submitDocumentUpload() {
  if (!selectedUploadFile) return;

  const btn = document.getElementById('btnUploadSubmit');
  const selectedModel = document.getElementById('modalModelSelect').value;
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span> Đang phân tích bố cục qua VLM...';

  const formData = new FormData();
  formData.append('file', selectedUploadFile);
  formData.append('model_name', selectedModel);

  try {
    const res = await fetch('/api/upload-document', { method: 'POST', body: formData });
    const data = await res.json();
    btn.disabled = false;
    btn.innerHTML = '<i class="fa-solid fa-play me-2"></i>BẮT ĐẦU PHÂN TÍCH & TẠO LỚP TƯƠNG TÁC';

    if (!data.success) {
      alert('Lỗi phân tích tài liệu: ' + data.error);
      return;
    }

    currentDoc = data;
    document.getElementById('activeModelBadge').innerHTML =
      `<i class="fa-solid fa-brain me-1"></i>VLM: ${selectedModel.split('/').pop()}`;
    document.getElementById('uploadModal').style.display = 'none';
    renderDocumentView(data);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = 'Thử lại';
    alert('Lỗi kết nối máy chủ: ' + err);
  }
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
    pageCard.appendChild(img);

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
          stepBox.title = elem.title || 'Bấm để tra cứu chi tiết';

          stepBox.onclick = (e) => {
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
          freeBox.title = elem.title || 'Chấm điểm để tra cứu vùng ảnh/bản đồ';

          freeBox.onclick = (e) => {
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
    setTimeout(() => box.classList.remove('active'), 2500);
  }
}

function onBoxClicked(elem, pageNum, stepBox) {
  document.querySelectorAll('.step-box').forEach((b) => b.classList.remove('active'));
  stepBox.classList.add('active');

  const oldPin = document.querySelector('.click-pin');
  if (oldPin) oldPin.remove();

  const box = elem.box_2d || [0, 0, 0, 0];
  const cx = (box[1] + box[3]) / 20.0;
  const cy = (box[0] + box[2]) / 20.0;

  inspectElementOrPoint(pageNum, cx, cy, elem.id, elem.title);
}

function onFreeformClicked(e, pageNum, pageCard, elem) {
  const rect = pageCard.getBoundingClientRect();
  const clickX_pct = ((e.clientX - rect.left) / rect.width) * 100.0;
  const clickY_pct = ((e.clientY - rect.top) / rect.height) * 100.0;

  const oldPin = document.querySelector('.click-pin');
  if (oldPin) oldPin.remove();

  const pin = document.createElement('div');
  pin.className = 'click-pin';
  pin.style.left = `${clickX_pct}%`;
  pin.style.top = `${clickY_pct}%`;
  pageCard.appendChild(pin);

  inspectElementOrPoint(pageNum, clickX_pct, clickY_pct, elem.id, elem.title);
}

async function inspectElementOrPoint(pageNum, clickX, clickY, elemId, elemTitle) {
  if (!currentDoc) return;

  const spinner = document.getElementById('contextSpinner');
  spinner.style.display = 'flex';
  document.getElementById('overviewView').style.display = 'none';
  document.getElementById('detailView').style.display = 'block';
  document.getElementById('btnResetOverview').style.display = 'block';
  document.getElementById('contextStatusText').innerText = `Đang tra cứu: ${elemTitle || 'Chi tiết'}...`;

  const formData = new FormData();
  formData.append('doc_id', currentDoc.doc_id);
  formData.append('page_num', pageNum);
  formData.append('click_x', clickX);
  formData.append('click_y', clickY);
  if (elemId) formData.append('element_id', elemId);
  if (elemTitle) formData.append('element_title', elemTitle);
  formData.append('model_name', document.getElementById('modalModelSelect').value);

  try {
    const res = await fetch('/api/inspect-point', { method: 'POST', body: formData });
    const data = await res.json();
    spinner.style.display = 'none';

    if (!data.success) {
      alert('Lỗi tra cứu: ' + data.error);
      return;
    }

    activePointData = data;
    renderPointDetail(data);
  } catch (err) {
    spinner.style.display = 'none';
    alert('Lỗi kết nối tra cứu: ' + err);
  }
}

function renderPointDetail(data) {
  document.getElementById('contextStatusText').innerText = `Đang xem: ${data.result.title || 'Chi tiết'}`;
  document.getElementById('pointCoords').innerText = `Trang ${data.page_num}`;

  document.getElementById('detailThumb').src = data.patch_b64;
  document.getElementById('detailTitle').innerText = data.result.title || 'Chi tiết được chọn';
  document.getElementById('detailSummary').innerText = data.result.summary || '';
  document.getElementById('detailExplanation').innerHTML =
    renderSafeMarkdown(data.result.detailed_explanation || 'Không có giải thích chi tiết.');

  const tableContainer = document.getElementById('detailTableContainer');
  if (data.result.table_markdown && data.result.table_markdown.trim()) {
    tableContainer.style.display = 'block';
    tableContainer.innerHTML = renderSafeMarkdown(data.result.table_markdown);
  } else {
    tableContainer.style.display = 'none';
  }

  const citBox = document.getElementById('citationContent');
  if (data.result.context_citations && data.result.context_citations.length > 0) {
    let citHtml = '';
    data.result.context_citations.forEach((c) => {
      citHtml += `
        <div class="mb-2">
          <div class="fw-bold text-primary small"><i class="fa-solid fa-bookmark me-1"></i>${c.source || 'Trích dẫn văn bản'}</div>
          <div>"${c.quote}"</div>
        </div>
      `;
    });
    citBox.innerHTML = citHtml;
    document.getElementById('citationBox').style.display = 'block';
  } else {
    document.getElementById('citationBox').style.display = 'none';
  }

  const notesBox = document.getElementById('notesBox');
  if (data.result.important_notes && data.result.important_notes.trim()) {
    notesBox.style.display = 'block';
    document.getElementById('notesContent').innerText = data.result.important_notes;
  } else {
    notesBox.style.display = 'none';
  }

  document.getElementById('askInput').value = '';
  document.getElementById('askAnswerBox').style.display = 'none';
}

function renderOverviewPanel(doc) {
  document.getElementById('infoFileName').innerText = doc.filename;
  document.getElementById('infoTotalPages').innerText = `${doc.total_pages} trang`;
  document.getElementById('infoTotalElements').innerText = `${doc.total_elements} đối tượng`;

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
        item.innerHTML = `
          <div class="d-flex justify-content-between align-items-center">
            <span class="badge bg-secondary small">Trang ${p.page_num}</span>
            <span class="badge ${elem.type === 'box' ? 'bg-primary' : 'bg-success'} text-uppercase">${elem.label}</span>
          </div>
          <div class="fw-bold small text-dark mt-1">${elem.title || 'Thành phần trực quan'}</div>
          <div class="text-muted" style="font-size: 0.75rem;">${elem.description || 'Bấm để di chuyển tới vị trí trên trang'}</div>
        `;
        item.onclick = () => scrollToBox(boxId);
        container.appendChild(item);
      });
    }
  });

  if (!hasElem) {
    container.innerHTML = '<div class="alert alert-info small">Không phát hiện biểu đồ hoặc sơ đồ trên tài liệu này.</div>';
  }
}

function switchOverviewMode() {
  document.getElementById('overviewView').style.display = 'block';
  document.getElementById('detailView').style.display = 'none';
  document.getElementById('btnResetOverview').style.display = 'none';
  document.getElementById('contextStatusText').innerText = 'Chế độ Tổng quan tài liệu';
  document.querySelectorAll('.step-box').forEach((b) => b.classList.remove('active'));
  const pin = document.querySelector('.click-pin');
  if (pin) pin.remove();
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
  formData.append('point_title', activePointData.result.title || '');
  formData.append('question', q);
  formData.append('model_name', document.getElementById('modalModelSelect').value);

  try {
    const res = await fetch('/api/ask-point', { method: 'POST', body: formData });
    const d = await res.json();
    if (d.success) {
      box.innerHTML = `<b>AI Trả lời:</b>\n${d.answer}`;
    } else {
      box.innerHTML = `<span class="text-danger">Lỗi: ${d.error}</span>`;
    }
  } catch (err) {
    box.innerHTML = `<span class="text-danger">Lỗi kết nối: ${err}</span>`;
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
  showUploadModal();
};
