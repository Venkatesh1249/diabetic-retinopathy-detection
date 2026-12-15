const imageInput = document.getElementById("imageInput");
const fileName = document.getElementById("fileName");
const predictButton = document.getElementById("predictButton");

if (imageInput) {
    imageInput.addEventListener("change", function () {
        fileName.textContent = this.files.length
            ? this.files[0].name
            : "No image selected";
    });
}

const form = document.querySelector("form");

if (form) {
    form.addEventListener("submit", function () {
        predictButton.disabled = true;
        predictButton.textContent = "Processing image...";
    });
}
