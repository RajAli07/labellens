(function () {
  const fileInput = document.querySelector('input[type="file"]');
  const textInput = document.querySelector('textarea[name="ingredients_text"], textarea#ingredients_text, textarea');
  if (!fileInput || !textInput) return;

  const statusEl = document.createElement("div");
  statusEl.style.fontSize = "0.9rem";
  statusEl.style.marginTop = "8px";
  fileInput.insertAdjacentElement("afterend", statusEl);

  async function preprocessImage(file) {
    const img = await createImageBitmap(file);
    const maxWidth = 1400;
    const scale = img.width > maxWidth ? maxWidth / img.width : 1;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(img.width * scale);
    canvas.height = Math.round(img.height * scale);
    const ctx = canvas.getContext("2d");
    ctx.filter = "grayscale(100%) contrast(140%)";
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;

    try {
      statusEl.textContent = "Preparing image for OCR...";
      const processedCanvas = await preprocessImage(file);

      const result = await Tesseract.recognize(processedCanvas, "eng", {
        logger: (m) => {
          if (m.status === "recognizing text" && typeof m.progress === "number") {
            statusEl.textContent = `Scanning label: ${Math.round(m.progress * 100)}%`;
          }
        },
      });

      const cleanedText = (result.data.text || "")
        .replace(/\r/g, "")
        .replace(/\n{2,}/g, "\n")
        .trim();

      if (cleanedText) {
        textInput.value = cleanedText;
        textInput.dispatchEvent(new Event("input", { bubbles: true }));
        fileInput.value = "";
        statusEl.textContent = "Text extracted. Review ingredients and click Analyze.";
      } else {
        fileInput.value = "";
        statusEl.textContent = "No readable text found. Try a closer, well-lit photo or type manually.";
      }
    } catch (err) {
      fileInput.value = "";
      statusEl.textContent = "OCR failed on this image. Please type ingredients manually.";
    }
  });
})();
