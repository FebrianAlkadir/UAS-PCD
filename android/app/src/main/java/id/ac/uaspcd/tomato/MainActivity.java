package id.ac.uaspcd.tomato;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.net.Uri;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int PICK_IMAGE_REQUEST = 7;
    private static final int IMAGE_SIZE = 224;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private Interpreter interpreter;
    private List<String> labels = Collections.emptyList();
    private ImageView preview;
    private TextView result;
    private Button chooseButton;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildScreen();
        try {
            interpreter = new Interpreter(loadAsset("model.tflite"));
            labels = loadLabels();
            result.setText("Model siap. Pilih foto daun tomat untuk mulai.");
        } catch (IOException | RuntimeException exception) {
            result.setText(
                    "Model belum dipasang. Salin model.tflite dan labels.txt hasil training "
                            + "ke android/app/src/main/assets/, lalu build ulang."
            );
            chooseButton.setEnabled(false);
        }
    }

    private void buildScreen() {
        ScrollView scrollView = new ScrollView(this);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(20), dp(24), dp(20), dp(24));
        content.setGravity(Gravity.CENTER_HORIZONTAL);
        scrollView.addView(content);

        TextView title = new TextView(this);
        title.setText("Deteksi Penyakit Daun Tomat");
        title.setTextSize(22);
        title.setGravity(Gravity.CENTER);
        content.addView(title, matchWrap());

        TextView subtitle = new TextView(this);
        subtitle.setText("Inferensi sepenuhnya offline di perangkat");
        subtitle.setTextSize(15);
        subtitle.setGravity(Gravity.CENTER);
        content.addView(subtitle, matchWrap());

        preview = new ImageView(this);
        preview.setAdjustViewBounds(true);
        preview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        LinearLayout.LayoutParams imageParams = matchWrap();
        imageParams.topMargin = dp(20);
        content.addView(preview, imageParams);

        chooseButton = new Button(this);
        chooseButton.setText("Pilih foto");
        chooseButton.setOnClickListener(view -> chooseImage());
        LinearLayout.LayoutParams buttonParams = matchWrap();
        buttonParams.topMargin = dp(16);
        content.addView(chooseButton, buttonParams);

        result = new TextView(this);
        result.setTextSize(16);
        result.setGravity(Gravity.CENTER);
        result.setPadding(0, dp(18), 0, 0);
        content.addView(result, matchWrap());
        setContentView(scrollView);
    }

    private void chooseImage() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/*");
        startActivityForResult(intent, PICK_IMAGE_REQUEST);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != PICK_IMAGE_REQUEST || resultCode != RESULT_OK
                || data == null || data.getData() == null) {
            return;
        }

        Uri imageUri = data.getData();
        chooseButton.setEnabled(false);
        result.setText("Memproses foto di perangkat...");
        executor.execute(() -> {
            try (InputStream stream = getContentResolver().openInputStream(imageUri)) {
                if (stream == null) {
                    throw new IOException("Foto tidak dapat dibuka.");
                }
                Bitmap bitmap = BitmapFactory.decodeStream(stream);
                if (bitmap == null) {
                    throw new IOException("Format foto tidak didukung.");
                }
                Bitmap resized = Bitmap.createScaledBitmap(bitmap, IMAGE_SIZE, IMAGE_SIZE, true);
                String prediction = predict(resized);
                runOnUiThread(() -> {
                    preview.setImageBitmap(bitmap);
                    result.setText(prediction);
                    chooseButton.setEnabled(true);
                });
            } catch (IOException | RuntimeException exception) {
                runOnUiThread(() -> {
                    result.setText("Gagal memproses foto: " + exception.getMessage());
                    chooseButton.setEnabled(true);
                });
            }
        });
    }

    private String predict(Bitmap bitmap) {
        ByteBuffer input = ByteBuffer.allocateDirect(
                4 * IMAGE_SIZE * IMAGE_SIZE * 3
        ).order(ByteOrder.nativeOrder());
        for (int y = 0; y < IMAGE_SIZE; y++) {
            for (int x = 0; x < IMAGE_SIZE; x++) {
                int pixel = bitmap.getPixel(x, y);
                input.putFloat((pixel >> 16) & 0xFF);
                input.putFloat((pixel >> 8) & 0xFF);
                input.putFloat(pixel & 0xFF);
            }
        }
        input.rewind();

        float[][] output = new float[1][labels.size()];
        interpreter.run(input, output);
        List<Integer> order = new ArrayList<>();
        for (int index = 0; index < labels.size(); index++) {
            order.add(index);
        }
        order.sort((left, right) -> Float.compare(output[0][right], output[0][left]));

        StringBuilder text = new StringBuilder("Hasil prediksi (top ")
                .append(Math.min(3, labels.size())).append("):");
        for (int rank = 0; rank < Math.min(3, order.size()); rank++) {
            int index = order.get(rank);
            text.append("\n")
                    .append(rank + 1)
                    .append(". ")
                    .append(labels.get(index))
                    .append(" — ")
                    .append(String.format(Locale.getDefault(), "%.1f%%", output[0][index] * 100));
        }
        return text.toString();
    }

    private ByteBuffer loadAsset(String name) throws IOException {
        try (InputStream input = getAssets().open(name)) {
            byte[] modelBytes = new byte[input.available()];
            int offset = 0;
            while (offset < modelBytes.length) {
                int read = input.read(modelBytes, offset, modelBytes.length - offset);
                if (read < 0) {
                    throw new IOException("File model tidak lengkap.");
                }
                offset += read;
            }
            ByteBuffer buffer = ByteBuffer.allocateDirect(modelBytes.length);
            buffer.order(ByteOrder.nativeOrder());
            buffer.put(modelBytes);
            buffer.rewind();
            return buffer;
        }
    }

    private List<String> loadLabels() throws IOException {
        List<String> values = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(getAssets().open("labels.txt"))
        )) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.trim().isEmpty()) {
                    values.add(line.trim());
                }
            }
        }
        if (values.isEmpty()) {
            throw new IOException("Daftar kelas labels.txt kosong.");
        }
        return values;
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        );
    }

    private int dp(int value) {
        return (int) (value * getResources().getDisplayMetrics().density + 0.5f);
    }

    @Override
    protected void onDestroy() {
        if (interpreter != null) {
            interpreter.close();
        }
        executor.shutdown();
        super.onDestroy();
    }
}
