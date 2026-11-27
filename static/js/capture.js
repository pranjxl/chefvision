/* Photo, camera and video capture for "Cook with my ingredients".
 *
 * Everything ends up as a list of image Files that is sent to /cook/detect/ in one multipart request.
 * - Photos: picked with the file input.
 * - Camera: getUserMedia preview, then a snapshot drawn to a canvas.
 * - Video: a few evenly spaced frames are drawn to a canvas in the browser, so the server only ever
 *   sees images and no video decoding library is needed.
 * Without JavaScript the plain file input in the form still works.
 */
(function () {
  "use strict";
  var form = document.getElementById("detect-form");
  if (!form) return;

  var MAX_IMAGES = parseInt(form.dataset.maxImages || "8", 10);
  var VIDEO_FRAMES = 5;
  var MAX_SIDE = 1280;

  var photoInput = document.getElementById("photo-input");
  var videoInput = document.getElementById("video-input");
  var videoLabel = document.getElementById("video-label");
  var cameraBtn = document.getElementById("camera-btn");
  var cameraBox = document.getElementById("camera-box");
  var cameraVideo = document.getElementById("camera-video");
  var snapBtn = document.getElementById("snap-btn");
  var closeBtn = document.getElementById("camera-close");
  var thumbs = document.getElementById("thumbs");
  var statusEl = document.getElementById("capture-status");

  var files = [];      // File objects, in the order they were added
  var urls = [];       // object URLs for the thumbnails, revoked on re-render
  var stream = null;

  function say(message) { statusEl.textContent = message || ""; }

  function render() {
    urls.forEach(function (u) { URL.revokeObjectURL(u); });
    urls = [];
    thumbs.textContent = "";
    files.forEach(function (file, index) {
      var url = URL.createObjectURL(file);
      urls.push(url);
      var box = document.createElement("div");
      box.className = "thumb";
      var img = document.createElement("img");
      img.src = url;
      img.alt = "Selected photo " + (index + 1);
      var remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", "Remove photo " + (index + 1));
      remove.addEventListener("click", function () { files.splice(index, 1); render(); say(""); });
      box.appendChild(img);
      box.appendChild(remove);
      thumbs.appendChild(box);
    });
  }

  function add(newFiles) {
    var images = Array.prototype.filter.call(newFiles, function (f) { return /^image\//.test(f.type); });
    var room = MAX_IMAGES - files.length;
    if (images.length > room) say("Only " + MAX_IMAGES + " photos at a time. Extra ones were skipped.");
    files = files.concat(images.slice(0, Math.max(room, 0)));
    render();
  }

  // ---- drag and drop onto the dropzone
  var dropzone = document.getElementById("dropzone");
  if (dropzone) {
    ["dragenter", "dragover"].forEach(function (t) {
      dropzone.addEventListener(t, function (e) { e.preventDefault(); dropzone.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach(function (t) {
      dropzone.addEventListener(t, function (e) { e.preventDefault(); dropzone.classList.remove("over"); });
    });
    dropzone.addEventListener("drop", function (e) { if (e.dataTransfer && e.dataTransfer.files) add(e.dataTransfer.files); });
  }

  // ---- photos
  photoInput.addEventListener("change", function () {
    add(photoInput.files);
    photoInput.value = "";   // we keep our own list; the request is rebuilt from it below
  });

  // The request body always comes from our list, so camera shots and video frames are included.
  document.body.addEventListener("htmx:configRequest", function (evt) {
    if (evt.detail.elt !== form) return;
    evt.detail.formData.delete("images");
    files.forEach(function (file) { evt.detail.formData.append("images", file, file.name); });
  });
  document.body.addEventListener("htmx:beforeRequest", function (evt) {
    if (evt.detail.elt !== form) return;
    if (!files.length) { evt.preventDefault(); say("Add a photo, take one with the camera, or choose a video first."); return; }
    stopCamera();
    say("");
  });

  function toFile(canvas, name) {
    return new Promise(function (resolve, reject) {
      canvas.toBlob(function (blob) {
        if (!blob) { reject(new Error("encode")); return; }
        resolve(new File([blob], name, { type: "image/jpeg" }));
      }, "image/jpeg", 0.9);
    });
  }

  function drawScaled(source, width, height) {
    var scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    var canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  // ---- camera
  function stopCamera() {
    if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
    cameraVideo.srcObject = null;
    cameraBox.hidden = true;
  }

  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    cameraBtn.hidden = false;
    cameraBtn.addEventListener("click", function () {
      navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } }, audio: false })
        .then(function (s) { stream = s; cameraVideo.srcObject = s; cameraBox.hidden = false; say(""); })
        .catch(function () { say("We couldn't open the camera. Check the browser's camera permission, or choose photos instead."); });
    });
    snapBtn.addEventListener("click", function () {
      if (!cameraVideo.videoWidth) { say("The camera is still starting. Try again in a second."); return; }
      if (files.length >= MAX_IMAGES) { say("Only " + MAX_IMAGES + " photos at a time."); return; }
      var canvas = drawScaled(cameraVideo, cameraVideo.videoWidth, cameraVideo.videoHeight);
      toFile(canvas, "camera-" + Date.now() + ".jpg").then(function (file) { add([file]); say("Photo added. Take more, or press Find ingredients."); });
    });
    closeBtn.addEventListener("click", stopCamera);
  }

  // ---- video: grab a few frames in the browser
  function once(element, eventName, ms) {
    return new Promise(function (resolve, reject) {
      var timer = setTimeout(function () { reject(new Error("timeout")); }, ms || 15000);
      element.addEventListener(eventName, function handler() {
        clearTimeout(timer);
        element.removeEventListener(eventName, handler);
        resolve();
      });
    });
  }

  function extractFrames(file, count) {
    var url = URL.createObjectURL(file);
    var video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    video.src = url;
    var frames = [];
    return once(video, "loadedmetadata")
      .then(function () {
        if (!isFinite(video.duration) || video.duration <= 0 || !video.videoWidth) throw new Error("unreadable");
        var chain = Promise.resolve();
        for (var i = 0; i < count; i++) {
          (function (index) {
            chain = chain.then(function () {
              var seeked = once(video, "seeked");
              video.currentTime = video.duration * (index + 0.5) / count;
              return seeked;
            }).then(function () {
              return toFile(drawScaled(video, video.videoWidth, video.videoHeight), "video-frame-" + (index + 1) + ".jpg");
            }).then(function (frame) { frames.push(frame); });
          })(i);
        }
        return chain;
      })
      .then(function () { URL.revokeObjectURL(url); return frames; })
      .catch(function (err) { URL.revokeObjectURL(url); throw err; });
  }

  videoLabel.hidden = false;
  videoInput.addEventListener("change", function () {
    var file = videoInput.files[0];
    videoInput.value = "";
    if (!file) return;
    var room = MAX_IMAGES - files.length;
    if (room < 1) { say("Remove a photo first. Only " + MAX_IMAGES + " images at a time."); return; }
    say("Reading the video…");
    extractFrames(file, Math.min(VIDEO_FRAMES, room))
      .then(function (frames) { add(frames); say("Added " + frames.length + " frames from the video. Press Find ingredients."); })
      .catch(function () { say("We couldn't read that video. Try another file, or take photos instead."); });
  });

  window.addEventListener("pagehide", stopCamera);
})();
