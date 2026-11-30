#include <chrono>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>

#include "photo_booth/AppConfig.hpp"
#include "photo_booth/ImageCapture.hpp"
#include "photo_booth/ImageProcessing.hpp"
#include "photo_booth/PlotDisplay.hpp"

namespace {

constexpr char kHistogramWindowName[] = "Photo Booth - Histogram";

constexpr double kFpsUpdateIntervalSeconds = 1.0;
constexpr int kHistogramUpdateInterval = 10;

struct ProcessingState {
  bool inversion_enabled{false};
  bool histogram_enabled{false};
  bool performance_overlay_enabled{false};

  // My additions

  //grayscale
  bool grayscale_enabled{false};

  //uniform quantization
  bool uniform_quantization{false};
  int levels{0};

  //igs
  bool igs_enabled{false};

  //color channels
  bool channel_switch{false};
  int times_pressed{0};

  //histogram equalization
  bool hist_equal{false};

  //frequency domain filtering
  double cutoff;
  int order{0};
  int filter{0};
  bool frequency_filter{false};

  //affine transform
  bool affine_transform{false};
  double angle;
  double scaleX;
  double scaleY;
  double translateX;
  double translateY;

  //spatial filtering
  bool spatial_filter{false};
  cv::Mat filterKernel= cv::Mat::zeros(3, 3, CV_64F);
  int filter_mode{0};

  //log polar
  bool log_polar{false};

  //perspective transform
  bool perspective_transform{false};
  cv::Mat transformCoords = cv::Mat::zeros(2, 4, CV_32S);
  int clickNumber{0};

  //harris corner
  int corner_count{0};
  double threshold{0.0};
  bool harris_corner{false};

  //fast corner
  int threshFAST{0};
  bool fast_corner{false};

  //data embedding
  double alpha{0.0};
  bool data_embedding{false};
  cv::Mat watermark;
  cv::Size watermarkSize;
};

cv::Mat processFrame(const cv::Mat& frame,
                     const photo_booth::ProcessingConfig& config,
                     const ProcessingState& state) {
  cv::Mat processed_frame = frame.clone();

  /**
   * Image-processing operations
   *
   * Operations are placed in the pipeline according to the image
   * representation they expect and the desired processing order, not according
   * to whether they are controlled by configuration or interactively.
   */

  if (state.inversion_enabled) {
    processed_frame = photo_booth::invertImage(processed_frame);
  }

  if (config.channel_swap_enabled) {
    processed_frame = photo_booth::swapRedBlueChannels(processed_frame);
  }


  // My additions

  //grayscale
  if (state.grayscale_enabled) {
    processed_frame = photo_booth::Grayscale(processed_frame);
  }

  //uniform quantization
  if (state.uniform_quantization) {
    processed_frame = photo_booth::uniform_Quantization(processed_frame, state.levels);
  }

  //igs
  if (state.igs_enabled) {
    processed_frame = photo_booth::improved_Grayscale(processed_frame, state.levels);
  }

  //color channels
  if (state.channel_switch) {
    processed_frame = photo_booth::colorSwitch(processed_frame, state.times_pressed);
  }

  //histogram equalization
  if (state.hist_equal) {
    processed_frame = photo_booth::histogram_Equalization(processed_frame);
  }

  //frequency domain filtering
  if (state.frequency_filter) {
    processed_frame = photo_booth::generateFilterMask(processed_frame, state.filter, state.cutoff, state.order);
  }

  //affine transform
  if (state.affine_transform) {
    processed_frame = photo_booth::affineTransform(processed_frame, state.angle, state.scaleX, state.scaleY, state.translateX, state.translateY);
  }

  //spatial filtering
  if (state.spatial_filter) {
    processed_frame = photo_booth::spatialFilter(processed_frame, state.filterKernel);
  }

  //log polar
  if (state.log_polar) {
    processed_frame = photo_booth::logPolarTransform(processed_frame);
  }

  //perspective transform
  if (state.perspective_transform) {
    processed_frame = photo_booth::perspectiveTransform(processed_frame, state.transformCoords);
  }

  //harris corner
  if (state.harris_corner) {
    processed_frame = photo_booth::harrisCorner(processed_frame, state.threshold);
  }

  //fast corner
  if (state.fast_corner) {
    processed_frame = photo_booth::FASTCorner(processed_frame, state.threshFAST);
  }

  //data embedding
  if (state.data_embedding) {
    processed_frame = photo_booth::dataEmbedding(processed_frame, state.watermark, state.alpha);
    cv::imshow("Watermark", photo_booth::dataExtraction(processed_frame, state.watermarkSize));
  }

  return processed_frame;
}

void showPreviewFrame(const cv::Mat& frame,
                      const photo_booth::PreviewConfig& config,
                      const bool performance_overlay_enabled,
                      const double current_fps) {
  cv::Mat preview_frame = frame.clone();

  switch (config.rotation) {
    case 0:
      break;

    case 90:
      cv::rotate(preview_frame, preview_frame, cv::ROTATE_90_CLOCKWISE);
      break;

    case 180:
      cv::rotate(preview_frame, preview_frame, cv::ROTATE_180);
      break;

    case 270:
      cv::rotate(preview_frame, preview_frame, cv::ROTATE_90_COUNTERCLOCKWISE);
      break;
  }

  if (config.mirror) {
    cv::flip(preview_frame, preview_frame, 1);
  }

  //
  // Add display-only performance information after preview transformations.
  // This overlay does not modify the processed image.
  //
  if (performance_overlay_enabled) {
    const std::string fps_text = cv::format("FPS: %.1f", current_fps);
    const cv::Point text_origin{20, 40};

    //
    // Draw a dark outline first so the text remains readable over both
    // bright and dark image regions.
    //
    cv::putText(preview_frame, fps_text, text_origin, cv::FONT_HERSHEY_SIMPLEX,
                0.8, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);

    cv::putText(preview_frame, fps_text, text_origin, cv::FONT_HERSHEY_SIMPLEX,
                0.8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
  }

  cv::imshow(config.window_name, preview_frame);
}

void resetProcessingState(ProcessingState& state) {
  //
  // Close any auxiliary windows associated with the current runtime state.
  //
  if (state.histogram_enabled) {
    photo_booth::hidePlot(kHistogramWindowName);
  }

  //
  // Restore all runtime processing, analysis, and display settings to their
  // initial values. Configuration-controlled baseline operations are unchanged.
  //
  state = ProcessingState{};

  std::cout << "Photo Booth RESET: All runtime processing and display options "
               "OFF\n";
}

//my additions - perspective transform
void reset(ProcessingState& state) {
  state.transformCoords = cv::Mat::zeros(2, 4, CV_32S);
  state.clickNumber = 0;
}

void mouseCallback(int event, int x, int y, int flags, void* userdata) {
  auto& state = *static_cast<ProcessingState*>(userdata);
  if (event == cv::EVENT_LBUTTONDOWN) {
    if (state.clickNumber < 4) {
        state.transformCoords.at<int>(0, state.clickNumber) = x;
        state.transformCoords.at<int>(1, state.clickNumber) = y;
        state.clickNumber++;
    }
    else if (state.clickNumber == 4) {
      state.perspective_transform = true;
    }
  }
}

void printControls() {
  std::cout << "\nPhoto Booth controls:\n"
            << "\n"
            << "  Processing\n"
            << "    n      Toggle image negative/inversion\n"
            << "\n"
            << "  Analysis / display\n"
            << "    h      Toggle histogram display\n"
            << "    p      Toggle performance overlay\n"
	// My additions

	    //grayscale
	    << "    g      Toggle grayscale\n"

	    //uniform quantization
	    << "    u      Toggle uniform quantization\n"

	    //igs
	    << "    i      Toggle improved grayscale\n"

            //color channels
            << "    c      Toggle BGR channels\n"

	    //histogram equalization
	    << "    e      Toggle histogram equalization\n"

	    //frequency domain filtering
	    << "    f      Toggle frequency domain filtering\n"

	    //afine transform
	    << "    a      Toggle affine transform\n"

	    //spatial filtering
	    << "    s      Spatial filtering presets\n"
	    << "    m      Manual spatial filtering\n"

	    //log polar
	    << "    l      Toggle log polar transform\n"

	    //perspective transform
            << "    k      Toggle perspective transform\n"

	    //harris corner
	    << "    b      Toggle harris corner detection\n"

	    //fast corner
	    << "    d	   Toggle FAST corner detection\n"

            //data embedding
	    << "    w      Toggle data embedding\n"

            << "\n"
            << "  Application\n"
            << "    Space  Capture image\n"
            << "    Esc    Reset to startup state\n"
            << "    ?      Show controls\n"
            << "    q      Quit\n"
            << '\n';
}

bool handleKey(const int key, ProcessingState& state, const photo_booth::PreviewConfig& config) {
  switch (key) {
    //
    // Application controls.
    //
    case 'q':
    case 'Q':
      return false;

    case 27:
      resetProcessingState(state);
      break;

    case '?':
      printControls();
      break;

    //
    // Basic image processing.
    //
    case 'n':
    case 'N':
      state.inversion_enabled = !state.inversion_enabled;

      std::cout << "Image inversion: "
                << (state.inversion_enabled ? "ON" : "OFF") << '\n';
      break;

    //
    // Analysis and display.
    //
    case 'h':
    case 'H':
      state.histogram_enabled = !state.histogram_enabled;

      std::cout << "Histogram display: "
                << (state.histogram_enabled ? "ON" : "OFF") << '\n';

      if (!state.histogram_enabled) {
        photo_booth::hidePlot(kHistogramWindowName);
      }
      break;

    case 'p':
    case 'P':
      state.performance_overlay_enabled = !state.performance_overlay_enabled;

      std::cout << "Performance overlay: "
                << (state.performance_overlay_enabled ? "ON" : "OFF") << '\n';
      break;

    // My additions

    //grayscale
    case 'g':
    case 'G':
      state.grayscale_enabled = !state.grayscale_enabled;

      std::cout << "Grayscale: "
		<< (state.grayscale_enabled ? "ON" : "OFF") << '\n';
      break;

    //uniform quantization
    case 'u':
    case 'U':
      if (state.levels < 7) {
	state.levels = state.levels + 1;
	state.uniform_quantization = true;
	std::cout << "Levels: " << 256 / std::pow(2,state.levels) << '\n';
      }

      else {
	state.levels = 0;
	state.uniform_quantization = false;
	std::cout << "Levels: 256" << '\n';
      }
    break;

    //igs
    case 'i':
    case 'I':
      if (state.levels < 7) {
	state.levels = state.levels + 1;
	state.igs_enabled = true;
	std::cout << "Levels: " << 256 / std::pow(2,state.levels) << '\n';
      }

      else {
	state.levels = 0;
	state.igs_enabled = false;
	std::cout << "Levels: 256" << '\n';
      }
    break;

    //color channels
    case 'c':
    case 'C':
      if (state.times_pressed < 7) {
        state.times_pressed = state.times_pressed + 1;
        state.channel_switch = true;
      }

      else {
        state.times_pressed = 0;
        state.channel_switch = false;
      }
    break;

    //histogram equalization
    case 'e':
    case 'E':
      state.hist_equal = !state.hist_equal;

      std::cout << "Histogram Equalization: "
                << (state.hist_equal ? "ON" : "OFF") << '\n';
      break;

    //frequency domain filtering
    case 'f':
    case 'F':
      if (state.filter < 7) {
        state.filter = state.filter + 1;
       
	if (state.filter == 1) { 
          std::cout << "Cutoff: ";
          std::cin >> state.cutoff;
	}

        if (state.filter == 5) {
          std::cout << "Order: ";
          std::cin >> state.order;
        }

        state.frequency_filter = true;
 
        if (state.filter == 1) {
	  std::cout << "Filter type: Ideal Lowpass\n";
	}

	if (state.filter == 2) {
	  std::cout << "Filter type: Ideal Highpass\n";
	}

	if (state.filter == 3) {
	  std::cout << "Filter type: Guassian Lowpass\n";
	}

	if (state.filter == 4) {
	  std::cout << "Filter type: Guassian Highpass\n";
	}

	if (state.filter == 5) {
	  std::cout << "Filter type: Butterworth Lowpass\n";
	}

	if (state.filter == 6) {
	  std::cout << "Filter type: Butterworth Highpass\n";
	}

      }
      else {
        state.filter = 0;
        state.frequency_filter = false;
      }
      break;

    //affine transform
    case 'a':
    case 'A':
      if (!state.affine_transform) {
        std::cout << "Rotation angle: ";
        std::cin >> state.angle;

        std::cout << "Scale (x y): ";
        std::cin >> state.scaleX >> state.scaleY;

        std::cout << "Translation (x y): ";
        std::cin >> state.translateX >> state.translateY;
      }
      state.affine_transform = !state.affine_transform;
      break;

    //spatial filter
    case 's':
    case 'S':
      if (state.filter_mode == 5) {
        state.spatial_filter = false;
        state.filter_mode = 0;
      }
      else if (state.filter_mode == 0) {
        state.spatial_filter = true;
        state.filterKernel = (cv::Mat_<double>(3, 3) << 
	  0.1111, 0.1111, 0.1111, 
	  0.1111, 0.1111, 0.1111,
	  0.1111, 0.1111, 0.1111);
        std::cout << "Filter preset: Box Blur\n"; 
        state.filter_mode++;
      }
      else if (state.filter_mode == 1) {
        state.filterKernel = (cv::Mat_<double>(3, 3) << 
	  0.0625, 0.125, 0.0625,
	  0.125, 0.25, 0.125,
	  0.0625, 0.125, 0.0625);
        std::cout << "Filter preset: Gaussian Blur\n";
        state.filter_mode++;
      }
      else if (state.filter_mode == 2) {
        state.filterKernel = (cv::Mat_<double>(3, 3) << 
	  0.0, -1.0, 0.0,
	  -1.0, 5.0, -1.0,
	  0.0, -1.0, 0.0);
        std::cout << "Filter preset: Sharpen\n";
        state.filter_mode++;
      }
      else if (state.filter_mode == 3) {
        state.filterKernel = (cv::Mat_<double>(3, 3) << 
	  -1.0, 0.0, 1.0, 
	  -2.0, 0.0, 2.0,
	  -1.0, 0.0, 1.0);
        std::cout << "Filter Preset: Horizontal Edge Detection\n";
        state.filter_mode++;
      }
      else if (state.filter_mode == 4) {
        state.filterKernel = (cv::Mat_<double>(3, 3) << 
	  -1.0, -2.0, -1.0,
	  0.0, 0.0, 0.0,
	  1.0, 2.0, 1.0);
        std::cout << "Filter preset: Vertical Edge Detection\n";
        state.filter_mode++;
      }
      break;

    case 'm':
    case 'M':
      if (!state.spatial_filter) {
        std::cout << "Row 1 (1 2 3): ";
        std::cin >> state.filterKernel.at<double>(0, 0) >> state.filterKernel.at<double>(0, 1) >> state.filterKernel.at<double>(0, 2);
        std::cout << "Row 2 (1 2 3): ";
        std::cin >> state.filterKernel.at<double>(1, 0) >> state.filterKernel.at<double>(1, 1) >> state.filterKernel.at<double>(1, 2);
        std::cout << "Row 3 (1 2 3): ";
        std::cin >> state.filterKernel.at<double>(2, 0) >> state.filterKernel.at<double>(2, 1) >> state.filterKernel.at<double>(2, 2);
      }
      state.spatial_filter = !state.spatial_filter;
      break;

    //log polar
    case 'l':
    case 'L':
      state.log_polar = !state.log_polar;

      std::cout << "Log Polar Transform: "
		<< (state.log_polar ? "ON" : "OFF") << '\n';

      break;

    //perspective transform
    case 'k':
    case 'K':
      if (state.perspective_transform) {
        state.perspective_transform = false;
        cv::setMouseCallback(config.window_name, nullptr, nullptr);
      }
      else {
        if (state.clickNumber == 4) {
          reset(state);
        }
        cv::namedWindow(config.window_name);
        cv::setMouseCallback(config.window_name, mouseCallback, &state);
      }
      break;

    //harris corner
    case 'b':
    case 'B':
      if (state.corner_count == 5) {
        state.harris_corner = false;
        state.corner_count = 0;
        std::cout << "Harris Corner Detection: "
	          << (state.harris_corner ? "ON" : "OFF") << '\n';
      }
      else if (state.corner_count == 0) {
	state.harris_corner = true;
	state.corner_count++;
	state.threshold = 0.01;
	std::cout << "Harris Corner Detection: "
                  << (state.harris_corner ? "ON" : "OFF") << '\n';
	std::cout << "Corner Threshold: 1%\n";
      }
      else if (state.corner_count == 1) {
	state.corner_count++;
        state.threshold = 0.05;
        std::cout << "Corner Threshold: 5%\n";
      }
      else if (state.corner_count == 2) {
	state.corner_count++;
        state.threshold = 0.1;
        std::cout << "Corner Threshold: 10%\n";
      }
      else if (state.corner_count == 3) {
	state.corner_count++;
        state.threshold = 0.15;
        std::cout << "Corner Threshold: 15%\n";
      }
      else if (state.corner_count == 4) {
	state.corner_count++;
        state.threshold = 0.2;
        std::cout << "Corner Threshold: 20%\n";
      }
      break;

    //fast corner
    case 'd':
    case 'D':
      if (state.corner_count == 5) {
        state.fast_corner = false;
        state.corner_count = 0;
        std::cout << "FAST Corner Detection: "
                  << (state.fast_corner ? "ON" : "OFF") << '\n';
      }
      else if (state.corner_count == 0) {
        state.fast_corner = true;
        state.corner_count++;
        state.threshFAST = 10;
        std::cout << "FAST Corner Detection: "
                  << (state.fast_corner ? "ON" : "OFF") << '\n';
        std::cout << "Corner Threshold: 10\n";
      }
      else if (state.corner_count == 1) {
        state.corner_count++;
        state.threshFAST = 20;
        std::cout << "Corner Threshold: 20\n";
      }
      else if (state.corner_count == 2) {
        state.corner_count++;
        state.threshFAST = 30;
        std::cout << "Corner Threshold: 30\n";
      }
      else if (state.corner_count == 3) {
        state.corner_count++;
        state.threshFAST = 40;
        std::cout << "Corner Threshold: 40\n";
      }
      else if (state.corner_count == 4) {
        state.corner_count++;
        state.threshFAST = 50;
        std::cout << "Corner Threshold: 50\n";
      }
      break;

    //data embedding
    case 'w':
    case 'W':
      state.watermark = cv::imread("/home/mea5270/src/cpp/imgs361-photo-booth/media/stills/new_RIT_logo1_RGB_0.png", cv::IMREAD_UNCHANGED);
      state.watermarkSize = state.watermark.size();
      if (state.alpha == 50.0) {
	state.data_embedding = false;
	state.alpha = 0.0;
	std::cout << "Data Embedding: "
		  << (state.data_embedding ? "ON" : "OFF") << '\n';
      }
      else if (state.alpha == 0.0) {
	state.data_embedding = true;
	state.alpha = 10.0;
	std::cout << "Data Embedding: "
		  << (state.data_embedding ? "ON" : "OFF") << '\n';
      }
      else if (state.alpha == 10.0) {
	state.alpha = 20.0;
      }
      else if (state.alpha == 20.0) {
        state.alpha = 30.0;
      }
      else if (state.alpha == 30.0) {
        state.alpha = 40.0;
      }
      else if (state.alpha == 40.0) {
        state.alpha = 50.0;
      }
      break;

    default:
    break;

  }

  return true;
}

std::string makeTimestampFilename() {
  const auto now = std::chrono::system_clock::now();

  const std::time_t now_time = std::chrono::system_clock::to_time_t(now);

  std::tm utc_time{};
#if defined(_WIN32)
  gmtime_s(&utc_time, &now_time);
#else
  gmtime_r(&now_time, &utc_time);
#endif

  const auto milliseconds =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          now.time_since_epoch()) %
      1000;

  std::ostringstream filename;

  filename << std::put_time(&utc_time, "%Y-%m-%dT%H-%M-%S") << '.'
           << std::setw(3) << std::setfill('0') << milliseconds.count()
           << ".png";

  return filename.str();
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    //
    // Determine which configuration file to use.
    //
    std::filesystem::path config_path{"config.toml"};

    if (argc > 2) {
      std::cerr << "Usage: " << argv[0] << " [config.toml]\n";

      return EXIT_FAILURE;
    }

    if (argc == 2) {
      const std::string argument{argv[1]};

      if (argument == "-h" || argument == "--help") {
        std::cout << "Usage: " << argv[0] << " [config.toml]\n\n"
                  << "Runs the semester photo-booth "
                     "image-processing application.\n";

        return EXIT_SUCCESS;
      }

      config_path = argument;
    }

    //
    // Load the application configuration.
    //
    const auto config = photo_booth::loadConfig(config_path);

    //
    // Configure and open the camera.
    //
    photo_booth::ImageCapture camera(
        photo_booth::makeImageCaptureConfiguration(config.camera));

    if (!camera.open()) {
      std::cerr << camera.errorMessage() << '\n';

      return EXIT_FAILURE;
    }

    std::cout << camera << '\n';

    //
    // Create the save directory if it does not already exist.
    //
    const std::filesystem::path save_directory{config.capture.save_directory};

    std::filesystem::create_directories(save_directory);
    std::cout << "Capture directory: " << save_directory << '\n';

    //
    // Create the preview window.
    //
    cv::namedWindow(config.preview.window_name, cv::WINDOW_AUTOSIZE);

    //
    // Runtime state for optional processing, analysis, and display operations.
    //
    ProcessingState processing_state;

    //
    // Display the available keyboard controls.
    //
    printControls();

    //
    // State used to control the histogram display refresh rate.
    //
    // The histogram plot is intentionally refreshed less frequently than the
    // camera preview because updating the external Gnuplot display every frame
    // can block the main application loop. Initialize the counter so the first
    // histogram is displayed immediately when the feature is enabled.
    //
    int histogram_update_counter = kHistogramUpdateInterval - 1;

    //
    // State used to measure the effective application frame rate.
    //
    auto fps_interval_start = std::chrono::steady_clock::now();
    int fps_frame_count = 0;
    double current_fps = 0.0;

    //
    // Main application loop.
    //
    while (true) {
      if (!camera.read()) {
        std::cerr << camera.errorMessage() << '\n';

        return EXIT_FAILURE;
      }

      //
      // Apply the image-processing pipeline.
      //
      cv::Mat processed_frame =
          processFrame(camera.image(), config.processing, processing_state);

      //
      // Calculate and display the histogram, if enabled.
      //
      // The histogram plot is refreshed only once every
      // kHistogramUpdateInterval frames so the external Gnuplot display does
      // not unnecessarily limit the camera-processing frame rate.
      //
      if (processing_state.histogram_enabled) {
        ++histogram_update_counter;

        if (histogram_update_counter >= kHistogramUpdateInterval) {
          const cv::Mat histogram = photo_booth::calcHist(processed_frame);

          photo_booth::showPlot(histogram, kHistogramWindowName,
                                "Digital Count", "Number of Pixels");

          histogram_update_counter = 0;
        }
      } else {
        //
        // Prime the counter so the histogram is updated immediately the next
        // time the display is enabled.
        //
        histogram_update_counter = kHistogramUpdateInterval - 1;
      }

      //
      // Update the measured application frame rate.
      //
      ++fps_frame_count;

      const auto now = std::chrono::steady_clock::now();

      const double elapsed =
          std::chrono::duration<double>(now - fps_interval_start).count();

      if (elapsed >= kFpsUpdateIntervalSeconds) {
        current_fps = fps_frame_count / elapsed;

        fps_frame_count = 0;
        fps_interval_start = now;
      }

      //
      // Display the processed frame and optional performance overlay.
      //
      showPreviewFrame(processed_frame, config.preview,
                       processing_state.performance_overlay_enabled,
                       current_fps);

      //
      // Process keyboard input.
      //
      const int key = cv::waitKey(1);

      if (!handleKey(key, processing_state, config.preview)) {
        break;
      }

      if (key == ' ') {
        const auto filename = save_directory / makeTimestampFilename();

        if (cv::imwrite(filename.string(), processed_frame)) {
          std::cout << "Captured: " << filename << '\n';
        } else {
          std::cerr << "Failed to save image: " << filename << '\n';
        }
      }
    }

    cv::destroyAllWindows();
  } catch (const cv::Exception& error) {
    std::cerr << "OpenCV error: " << error.what() << '\n';

    return EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';

    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
