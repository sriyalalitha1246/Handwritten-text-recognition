const imageInput = document.getElementById("imageInput");
const processBtn = document.getElementById("processBtn");
const statusEl = document.getElementById("status");
const resultText = document.getElementById("resultText");
const saveCorrectionsBtn = document.getElementById("saveCorrectionsBtn");
const previewImage = document.getElementById("previewImage");
const previewPlaceholder = document.getElementById("previewPlaceholder");
const removeBtn = document.getElementById("removeBtn");
const speakBtn = document.getElementById("speakBtn");
const stopSpeakBtn = document.getElementById("stopSpeakBtn");
const voiceCorrectBtn = document.getElementById("voiceCorrectBtn");
const historyList = document.getElementById("historyList");
const historyEmpty = document.getElementById("historyEmpty");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");
const modelStatusEl = document.getElementById("modelStatus");
const statusInfoEl = document.getElementById("statusInfo");
const retrainBtn = document.getElementById("retrainBtn");

const stopSpeech = () => {
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
};

const resetPreview = () => {
  previewImage.src = "";
  previewImage.style.display = "none";
  previewPlaceholder.style.display = "block";
  imageInput.value = "";
  resultText.value = "";
  resultText.dataset.historyId = "";
  statusEl.textContent = "Awaiting upload.";
  stopSpeech();
};

imageInput.addEventListener("change", () => {
  if (!imageInput.files.length) {
    resetPreview();
    return;
  }

  const file = imageInput.files[0];
  previewImage.src = URL.createObjectURL(file);
  previewImage.style.display = "block";
  previewPlaceholder.style.display = "none";
  statusEl.textContent = "Image selected. Ready to process.";
});

removeBtn.addEventListener("click", () => {
  resetPreview();
});

// Save Corrections button handler
if (saveCorrectionsBtn) {
  saveCorrectionsBtn.addEventListener("click", async () => {
    const correctedText = resultText.value.trim();
    const historyId = resultText.dataset.historyId;

    if (!correctedText) {
      statusEl.textContent = "No text to save.";
      return;
    }

    if (!historyId) {
      statusEl.textContent = "Please upload and process an image first.";
      return;
    }

    saveCorrectionsBtn.disabled = true;
    statusEl.textContent = "Saving corrections...";

    try {
      const response = await fetch(`/history/${historyId}/update`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Requested-With": "XMLHttpRequest",
        },
        body: JSON.stringify({ text: correctedText }),
      });

      if (!response.ok) {
        statusEl.textContent = "Could not save corrections.";
        return;
      }

      // Update history item snippet
      const item = historyList?.querySelector(`.history__item[data-id="${historyId}"]`);
      if (item) {
        const snippet = item.querySelector(".history__text");
        if (snippet) {
          snippet.textContent = correctedText.length > 140 
            ? `${correctedText.slice(0, 140)}...` 
            : correctedText;
        }
      }

      statusEl.textContent = "✓ Corrections saved! Model is learning from your edits.";
    } catch (error) {
      statusEl.textContent = "Failed to reach the server.";
    } finally {
      saveCorrectionsBtn.disabled = false;
    }
  });
}

speakBtn.addEventListener("click", () => {
  const text = resultText.value.trim();
  if (!text) {
    statusEl.textContent = "No text to speak yet.";
    return;
  }

  if (!("speechSynthesis" in window)) {
    statusEl.textContent = "Voice output is not supported in this browser.";
    return;
  }

  stopSpeech();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "en-US";
  window.speechSynthesis.speak(utterance);
  statusEl.textContent = "Speaking recognized text...";
});

stopSpeakBtn.addEventListener("click", () => {
  stopSpeech();
  statusEl.textContent = "Speech stopped.";
});

processBtn.addEventListener("click", async () => {
  if (!imageInput.files.length) {
    statusEl.textContent = "Please choose an image first.";
    return;
  }

  const formData = new FormData();
  formData.append("image", imageInput.files[0]);

  processBtn.disabled = true;
  statusEl.textContent = "Processing image...";
  resultText.value = "";

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      statusEl.textContent = data.error || "Something went wrong.";
      return;
    }

    resultText.value = data.text || "";
    resultText.dataset.historyId = String(data.history_id || "");
    const source = data.source ? ` (${data.source})` : "";
    const htrText = (data.htr_text || "").trim();
    const ocrText = (data.ocr_text || "").trim();
    if ((data.text || "").trim()) {
      const details = [];
      if (htrText) {
        details.push(`HTR: ${htrText.slice(0, 40)}${htrText.length > 40 ? "..." : ""}`);
      }
      if (ocrText) {
        details.push(`OCR: ${ocrText.slice(0, 40)}${ocrText.length > 40 ? "..." : ""}`);
      }
      const detailText = details.length ? ` ${details.join(" | ")}` : "";
      statusEl.textContent = `Image uploaded successfully. Recognition complete${source}.${detailText}`;
    } else {
      const htrErr = data?.error_detail?.htr;
      const tessErr = data?.error_detail?.tesseract;
      if (htrErr || tessErr) {
        const details = [
          htrErr ? `HTR: ${htrErr}` : null,
          tessErr ? `Tesseract: ${tessErr}` : null,
        ]
          .filter(Boolean)
          .join(" | ");
        statusEl.textContent = `Image uploaded, but OCR returned no text. ${details}`;
      } else {
        statusEl.textContent = "Image uploaded, but no readable text was detected. Try a clearer image or different handwriting sample.";
      }
    }

    if (historyList && data.history_id) {
      const item = document.createElement("article");
      item.className = "history__item";
      item.dataset.id = data.history_id;

      const title = document.createElement("div");
      title.className = "history__title";
      title.textContent = imageInput.files[0].name;

      const time = document.createElement("div");
      time.className = "history__time";
      time.textContent = data.created_at || new Date().toISOString();

      const snippet = document.createElement("p");
      snippet.className = "history__text";
      const text = (data.text || "").trim();
      snippet.textContent = text.length > 140 ? `${text.slice(0, 140)}...` : text;

      const actions = document.createElement("div");
      actions.className = "history__actions";

      const txtLink = document.createElement("a");
      txtLink.className = "ghost";
      txtLink.href = `/download/${data.history_id}?format=txt`;
      txtLink.textContent = "TXT";

      const pdfLink = document.createElement("a");
      pdfLink.className = "ghost";
      pdfLink.href = `/download/${data.history_id}?format=pdf`;
      pdfLink.textContent = "PDF";

      const deleteBtn = document.createElement("button");
      deleteBtn.className = "ghost danger icon-only history__delete";
      deleteBtn.type = "button";
      deleteBtn.setAttribute("aria-label", "Remove history item");
      deleteBtn.innerHTML =
        '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
        '<path d="M9 3h6l1 2h4v2H4V5h4l1-2zm1 7h2v8h-2v-8zm4 0h2v8h-2v-8zM7 10h2v8H7v-8z" />' +
        "</svg>";

      actions.append(txtLink, pdfLink, deleteBtn);
      item.append(title, time, snippet, actions);
      historyList.prepend(item);
      if (historyEmpty) {
        historyEmpty.remove();
      }
    }
  } catch (error) {
    statusEl.textContent = "Failed to reach the server.";
  } finally {
    processBtn.disabled = false;
  }
});

if (historyList) {
  historyList.addEventListener("click", async (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }

    const deleteButton = target.closest(".history__delete");
    if (!deleteButton) {
      return;
    }

    const item = deleteButton.closest(".history__item");
    if (!item) {
      return;
    }

    const historyId = item.dataset.id;
    if (!historyId) {
      return;
    }

    try {
      const response = await fetch(`/history/${historyId}/delete`, {
        method: "POST",
        headers: {
          "X-Requested-With": "XMLHttpRequest",
        },
      });

      if (!response.ok) {
        statusEl.textContent = "Could not remove history item.";
        return;
      }

      item.remove();
      if (resultText.dataset.historyId === String(historyId)) {
        resultText.dataset.historyId = "";
      }
      if (!historyList.querySelector(".history__item")) {
        const empty = document.createElement("p");
        empty.className = "history__empty";
        empty.id = "historyEmpty";
        empty.textContent = "No history yet.";
        historyList.append(empty);
      }
    } catch (error) {
      statusEl.textContent = "Failed to reach the server.";
    }
  });
}

if (clearHistoryBtn) {
  clearHistoryBtn.addEventListener("click", async () => {
    if (!historyList || !historyList.querySelector(".history__item")) {
      statusEl.textContent = "History is already empty.";
      return;
    }

    const confirmed = window.confirm("Clear all history entries?");
    if (!confirmed) {
      return;
    }

    try {
      const response = await fetch("/history/clear", {
        method: "POST",
        headers: {
          "X-Requested-With": "XMLHttpRequest",
        },
      });

      if (!response.ok) {
        statusEl.textContent = "Could not clear history.";
        return;
      }

      historyList.innerHTML = "";
      const empty = document.createElement("p");
      empty.className = "history__empty";
      empty.id = "historyEmpty";
      empty.textContent = "No history yet.";
      historyList.append(empty);
      resultText.dataset.historyId = "";
      statusEl.textContent = "History cleared.";
    } catch (error) {
      statusEl.textContent = "Failed to reach the server.";
    }
  });
}

const getSpeechRecognition = () => {
  const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    return null;
  }
  const recognition = new SpeechRecognition();
  recognition.lang = "en-US";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;
  return recognition;
};

const applyVoiceCorrection = async (transcript) => {
  const text = resultText.value;
  const start = resultText.selectionStart ?? 0;
  const end = resultText.selectionEnd ?? 0;
  let nextText = "";
  if (start === end) {
    nextText = transcript;
  } else {
    const before = text.slice(0, start);
    const after = text.slice(end);
    nextText = `${before}${transcript}${after}`;
  }
  resultText.value = nextText;

  const historyId = resultText.dataset.historyId;
  if (!historyId) {
    statusEl.textContent = "Correction applied locally. Upload to save history.";
    return;
  }

  try {
    const response = await fetch(`/history/${historyId}/update`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Requested-With": "XMLHttpRequest",
      },
      body: JSON.stringify({ text: nextText }),
    });

    if (!response.ok) {
      statusEl.textContent = "Could not save corrections.";
      return;
    }

    const item = historyList?.querySelector(`.history__item[data-id="${historyId}"]`);
    const snippet = item?.querySelector(".history__text");
    if (snippet) {
      const trimmed = nextText.trim();
      snippet.textContent = trimmed.length > 140 ? `${trimmed.slice(0, 140)}...` : trimmed;
    }

    statusEl.textContent = "Corrections saved to history.";
  } catch (error) {
    statusEl.textContent = "Failed to reach the server.";
  }
};

if (voiceCorrectBtn) {
  voiceCorrectBtn.addEventListener("click", () => {
    if (!resultText.value.trim()) {
      statusEl.textContent = "No text available to correct.";
      return;
    }

    const recognition = getSpeechRecognition();
    if (!recognition) {
      statusEl.textContent = "Speech recognition is not supported in this browser.";
      return;
    }

    statusEl.textContent = "Listening... speak your correction.";

    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript.trim();
      if (!transcript) {
        statusEl.textContent = "No speech detected.";
        return;
      }
      applyVoiceCorrection(transcript);
    };

    recognition.onerror = () => {
      statusEl.textContent = "Could not capture voice input.";
    };

    recognition.onend = () => {
      if (statusEl.textContent === "Listening... speak your correction.") {
        statusEl.textContent = "Voice input ended.";
      }
    };

    recognition.start();
  });
}

// Active Learning: Load and display model status
const loadModelStatus = async () => {
  try {
    const response = await fetch("/api/model-status");
    const data = await response.json();

    if (data.active_learning_enabled) {
      modelStatusEl.style.display = "block";
      
      let statusText = `✓ Active Learning Enabled | Backend: ${data.backend}\n`;
      statusText += `Corrections accumulated: ${data.corrections_accumulated}`;
      
      if (data.last_retrain) {
        statusText += `\nLast retrain: ${new Date(data.last_retrain.timestamp).toLocaleString()}`;
      }
      
      statusInfoEl.textContent = statusText;
      
      if (data.should_retrain && retrainBtn) {
        retrainBtn.style.display = "inline-flex";
      }
    }
  } catch (error) {
    console.error("Failed to load model status:", error);
  }
};

// Retrain button handler
if (retrainBtn) {
  retrainBtn.addEventListener("click", async () => {
    retrainBtn.disabled = true;
    statusEl.textContent = "⏳ Retraining model...";
    
    try {
      const response = await fetch("/api/retrain", {
        method: "POST",
        headers: {
          "X-Requested-With": "XMLHttpRequest",
        },
      });

      const data = await response.json();
      
      if (response.ok) {
        statusEl.textContent = "✓ Model retrained successfully!";
        loadModelStatus(); // Refresh status
      } else {
        statusEl.textContent = data.error || "Retraining failed";
      }
    } catch (error) {
      statusEl.textContent = "Failed to retrain model";
    } finally {
      retrainBtn.disabled = false;
    }
  });
}

// Load model status on page load
document.addEventListener("DOMContentLoaded", () => {
  loadModelStatus();
  // Refresh status every 10 seconds
  setInterval(loadModelStatus, 10000);
});
