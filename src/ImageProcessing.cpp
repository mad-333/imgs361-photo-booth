#include "photo_booth/ImageProcessing.hpp"

#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

namespace photo_booth {

namespace {

void validateImage(const cv::Mat& image, const char* function_name) {
  if (image.empty()) {
    throw std::invalid_argument(std::string(function_name) +
                                ": input image is empty");
  }

  if (image.type() != CV_8UC3) {
    throw std::invalid_argument(std::string(function_name) +
                                ": input image must be CV_8UC3");
  }
}

}  // namespace

cv::Mat calcHist(const cv::Mat& image) {
  validateImage(image, "calcHist()");

  cv::Mat histogram = cv::Mat_<int>::zeros(3, 256);
  for (int row = 0; row < image.rows; ++row) {
    for (int column = 0; column < image.cols; ++column) {
      auto value = image.at<cv::Vec3b>(row, column);
      histogram.at<int>(0, value[0])++;
      histogram.at<int>(1, value[1])++;
      histogram.at<int>(2, value[2])++;
    }
  }

  return histogram;
}

cv::Mat swapRedBlueChannels(const cv::Mat& image) {
  validateImage(image, "swapRedBlueChannels()");

  cv::Mat output;

  cv::cvtColor(image, output, cv::COLOR_BGR2RGB);

  return output;
}

cv::Mat invertImage(const cv::Mat& image) {
  validateImage(image, "invertImage()");

  cv::Mat output;

  cv::bitwise_not(image, output);

  return output;
}


// My additions

//grayscale
cv::Mat Grayscale(const cv::Mat& image) {
  validateImage(image, "Grayscale()");  

  cv::Mat output;
  cv::Mat oneChannel;

  cv::cvtColor(image, oneChannel, cv::COLOR_BGR2GRAY);
  cv::cvtColor(oneChannel, output, cv::COLOR_GRAY2BGR);

  return output;
}

//uniform quantization
cv::Mat uniform_Quantization(const cv::Mat& image, const int levels) {
  validateImage(image, "uniform_Quantization()");

  cv::Mat output = image.clone();
  for (int r=0; r<output.rows; r++) {
    for (int c=0; c<output.cols; c++) {
      cv::Vec3b& pixel = output.at<cv::Vec3b>(r,c);
      pixel[0] = (pixel[0] >> levels) << levels;
      pixel[1] = (pixel[1] >> levels) << levels;
      pixel[2] = (pixel[2] >> levels) << levels;
    }
  }

  return output;
}

//igs
cv::Mat improved_Grayscale(const cv::Mat& image, const int levels) {
  validateImage(image, "improved_Grayscale()");

  cv::Mat output = image.clone();
  for (int r=0; r<output.rows; r++) {
    cv::Vec3b remainder(0, 0, 0);
    for (int c=0; c<output.cols; c++) {
      cv::Vec3b& pixel = output.at<cv::Vec3b>(r,c);

      //prevents wrap around
      for (int num=0; num<3; num++) {
	int pixel_wrap = pixel[num];
	int remainder_wrap = remainder[num];
	if (pixel_wrap + remainder_wrap < 255) {
	  pixel[num] = pixel[num] + remainder[num];
	}
	else {
	  pixel[num] = 255;
	}
      }

      remainder[0] = pixel[0] & ((1 << levels) - 1);
      remainder[1] = pixel[1] & ((1 << levels) - 1);
      remainder[2] = pixel[2] & ((1 << levels) - 1);

      pixel[0] = (pixel[0] >> levels) << levels;
      pixel[1] = (pixel[1] >> levels) << levels;
      pixel[2] = (pixel[2] >> levels) << levels;
    }
  }

  return output;
}

//color switch
cv::Mat colorSwitch(const cv::Mat& image, const int levels) {
  validateImage (image, "colorSwitch()");

  cv::Mat output = image.clone();
  for (int r=0; r<output.rows; r++) {
    for(int c=0; c<output.cols; c++) {
      cv::Vec3b& pixel = output.at<cv::Vec3b>(r,c);

      if (levels == 1) {
        pixel[1] = 0;
        pixel[2] = 0;
      }

      if (levels == 2) {
        pixel[0] = 0;
        pixel[2] = 0;
      }

      if (levels == 3) {
        pixel[0] = 0;
        pixel[1] = 0;
      }

      if (levels == 4) {
        pixel[2] = 0;
      }

      if (levels == 5) {
        pixel[1] = 0;
      }

      if (levels == 6) {
        pixel[0] = 0;
      }
    }
  }

  return output;
}

//histogram equalization
cv::Mat histogram_Equalization(const cv::Mat& image) {
  validateImage (image, "histogram_Equalization()");

  cv::Mat output = image.clone();
  int total_pixels = output.rows * output.cols;
  std::vector<cv::Mat> channels;
  cv::split(image, channels);

  for (int a=0; a<3; a++) {
    int hist[256] = {0};
    for (int r=0; r<channels[a].rows; r++) {
      for (int c=0; c<channels[a].cols; c++) {
        hist[channels[a].at<uchar>(r, c)]++;
      }
    }

    int cdf[256] = {0};
    cdf[0] = hist[0];

    for (int b=1; b<256; b++) {
      cdf[b] = cdf[b-1] + hist[b];
    }

    uchar lut[256];
    for (int l=0; l<256; l++) {
      int value = (cdf[l] * 255) / total_pixels;
      lut[l] = static_cast<uchar>(std::clamp(value, 0, 255));
    }

    cv::Mat& ch = channels[a];
    for (int r=0; r<ch.rows; r++) {
      for (int c=0; c<ch.cols; c++) {
        ch.at<uchar>(r, c) = lut[ch.at<uchar>(r, c)];
      }
    }
  }

  cv::merge(channels, output);
  return output;
}

//frequency domain filtering
void shiftDFT(cv::Mat& workingIMG) {
  workingIMG = workingIMG(cv::Rect(0, 0, workingIMG.cols & -2, workingIMG.rows & -2));
  int centerX = workingIMG.cols/2;
  int centerY = workingIMG.rows/2;

  cv::Mat q0(workingIMG, cv::Rect(0, 0, centerX, centerY));
  cv::Mat q1(workingIMG, cv::Rect(centerX, 0, centerX, centerY));
  cv::Mat q2(workingIMG, cv::Rect(0, centerY, centerX, centerY));
  cv::Mat q3(workingIMG, cv::Rect(centerX, centerY, centerX, centerY));

  cv::Mat temp;
  q0.copyTo(temp);
  q3.copyTo(q0);
  temp.copyTo(q3);
  q1.copyTo(temp);
  q2.copyTo(q1);
  temp.copyTo(q2);
}

cv::Mat generateFilterMask(const cv::Mat& image, const int type, const double cutoff, const int order) {
  int rows = image.rows;
  int cols = image.cols;

  cv::Mat filter = cv::Mat::zeros(rows, cols, CV_32FC2);

  double centerX = rows/2.0;
  double centerY = cols/2.0;

  //generate filter
  for(int a=0; a<rows; a++) {
    for (int b=0; b<cols; b++) {
      double dist = std::sqrt(std::pow(a-centerX, 2) + std::pow(b-centerY, 2));
      double value = 0.0;

      if (type == 1) {
	value = (dist <= cutoff) ? 1.0 : 0.0;
      }

      else if (type == 2) {
	value = (dist > cutoff) ? 1.0 : 0.0;
      }

      else if (type == 3) {
	value = std::exp(-std::pow(dist, 2)/(2.0*std::pow(cutoff, 2)));
      }

      else if (type == 4) {
	value = 1.0 - std::exp(-std::pow(dist, 2)/(2.0*std::pow(cutoff, 2)));
      }

      else if (type == 5) {
	value = 1.0/(1.0+std::pow(dist/cutoff, 2*order));
      }

      else if (type == 6) {
	value = 1.0/(1.0+std::pow(cutoff/dist, 2*order));
      }

      filter.at<cv::Vec2f>(a, b) = cv::Vec2f(static_cast<float>(value), static_cast<float>(value));
    }
  }
  
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  std::vector<cv::Mat> filteredChannels(3);

  //apply filter to all 3 channels
  for (int a=0; a<3; a++) {
    cv::Mat workIMG;
    channels[a].convertTo(workIMG, CV_32F);

    cv::Mat planes[] = {workIMG, cv::Mat::zeros(workIMG.size(), CV_32F)};
    cv::Mat complexIMG;
    cv::merge(planes, 2, complexIMG);

    cv::dft(complexIMG, complexIMG);

    shiftDFT(complexIMG);

    cv::mulSpectrums(complexIMG, filter, complexIMG, 0);

    shiftDFT(complexIMG);

    cv::Mat inverseIMG;
    cv::idft(complexIMG, inverseIMG, cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE); 

    cv::normalize(inverseIMG, inverseIMG, 0, 255, cv::NORM_MINMAX, CV_8U);
    filteredChannels[a] = inverseIMG;
  }

  cv::Mat output;
  cv::merge(filteredChannels, output);
  return output;
}

//spatial filtering
cv::Mat spatialFilter(const cv::Mat& image, const cv::Mat& filterKernel) {
  cv::Mat output = image.clone();
  int rows = output.rows;
  int cols = output.cols;

  for (int x=0; x<rows; x++) {
    for (int y=0; y<cols; y++) {
      double sumBlue = 0.0;
      double sumGreen = 0.0;
      double sumRed = 0.0;

      for (int a=-1; a<=1; a++) {
	for (int b=-1; b<=1; b++) {
	  int neighborX = std::clamp(x+a, 0, rows-1);
	  int neighborY = std::clamp(y+b, 0, cols-1);

	  cv::Vec3b pixel = image.at<cv::Vec3b>(neighborX, neighborY);
	  double filter = filterKernel.at<double>(a+1, b+1);

	  sumBlue += pixel[0]*filter;
	  sumGreen += pixel[1]*filter;
	  sumRed += pixel[2]*filter;
        }
      }
      output.at<cv::Vec3b>(x, y) = cv::Vec3b(
	static_cast<uchar>(std::clamp(std::round(sumBlue), 0.0, 255.0)),
	static_cast<uchar>(std::clamp(std::round(sumGreen), 0.0, 255.0)),
	static_cast<uchar>(std::clamp(std::round(sumRed), 0.0, 255.0))
      );
    }
  }
  return output;
}

//affine transform
cv::Mat affineTransform(const cv::Mat& image, const double angle, const double scaleX, const double scaleY, const double translateX, const double translateY) {
  double radian = angle*(std::numbers::pi/180.0);
  double cos = std::cos(radian);
  double sin = std::sin(radian);

  double cx = image.cols / 2.0;
  double cy = image.rows / 2.0;

  double a = scaleX * cos;
  double b = -scaleY * sin;
  double c = scaleX * sin;
  double d = scaleY * cos;

  double tx = cx - (a*cx + b*cy) + translateX;
  double ty = cy - (c*cx + d*cy) + translateY;

  cv::Mat matrix = (cv::Mat_<double>(2, 3) <<
    a, b, tx,
    c, d, ty
    );

  cv::Mat output = image.clone();
  cv::warpAffine(image, output, matrix, image.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar());
  return output;
}

//log polar
cv::Mat logPolarTransform(const cv::Mat& image) {
  cv::Mat output = image.clone();

  cv::Mat mapX(output.size(), CV_32F);
  cv::Mat mapY(output.size(), CV_32F);

  int rows = output.rows;
  int cols = output.cols;

  double centerX = cols/2.0;
  double centerY = rows/2.0;

  double maxRad = std::sqrt(centerX*centerX + centerY*centerY);

  double scale = std::log(maxRad)/rows;

  for (int a=0; a<rows; a++) {
    double rho = a;
    double rad = std::exp(rho*scale);
    for (int b=0; b<cols; b++) {
      double theta = (double)b/(double)cols*2.0*std::numbers::pi;
      double x = centerX+rad*std::cos(theta);
      double y = centerY+rad*std::sin(theta);

      mapX.at<float>(a, b) = static_cast<float>(x);
      mapY.at<float>(a, b) = static_cast<float>(y);
    }
  }
  cv::remap(image, output, mapX, mapY, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
  return output;
}

//perspective transform
cv::Mat perspectiveTransform(const cv::Mat& image, const cv::Mat& coordinates) {
  std::vector<cv::Point2f> points(4);
  for (int i = 0; i <4 ; i++) {
    points[i] = cv::Point2f(coordinates.at<int>(0, i), coordinates.at<int>(1, i));
  }

  std::vector<cv::Point2f> orderedPts(4);

  std::sort(points.begin(), points.end(), [](const cv::Point& a, const cv::Point& b) {
    return a.x < b.x;
  });

  if (points[0].y < points[1].y) {
    orderedPts[0] = points[0];
    orderedPts[3] = points[1];
  }
  else {
    orderedPts[0] = points[1];
    orderedPts[3] = points[0];
  }

  if (points[2].y < points[3].y) {
    orderedPts[1] = points[2];
    orderedPts[2] = points[3];
  }
  else {
    orderedPts[1] = points[3];
    orderedPts[2] = points[2];
  }

  int widthA = static_cast<int>(cv::norm(orderedPts[2] - orderedPts[3]));
  int widthB = static_cast<int>(cv::norm(orderedPts[1] - orderedPts[0]));
  int maxWidth = std::max(widthA, widthB);

  int heightA = static_cast<int>(cv::norm(orderedPts[1] - orderedPts[2]));
  int heightB = static_cast<int>(cv::norm(orderedPts[0] - orderedPts[3]));
  int maxHeight = std::max(heightA, heightB);

  std::vector<cv::Point2f> endCoords = {
    cv::Point(0, 0),
    cv::Point(maxWidth - 1, 0),
    cv::Point(maxWidth - 1, maxHeight - 1), 
    cv::Point(0, maxHeight - 1)
  };

  cv::Mat perspective = cv::getPerspectiveTransform(orderedPts, endCoords);
  cv::Mat output = image.clone();
  cv::warpPerspective(image, output, perspective, cv::Size(maxWidth, maxHeight));

  return output;
}

// harris corner
cv::Mat harrisCorner(const cv::Mat& image, const double threshRatio) { 
  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  int rows = gray.rows; 
  int cols = gray.cols; 

  cv::Mat gradientX = cv::Mat::zeros(rows, cols, CV_64F); 
  cv::Mat gradientY = cv::Mat::zeros(rows, cols, CV_64F); 
  for (int r = 1; r < rows - 1; ++r) { 
    for(int c = 1; c < cols - 1; ++c) { 
      double valueX = -gray.at<uchar>(r-1, c-1) + gray.at<uchar>(r-1, c+1) 
      -2*gray.at<uchar>(r, c-1) + 2*gray.at<uchar>(r, c+1) 
      -gray.at<uchar>(r+1, c-1) + gray.at<uchar>(r+1, c+1); 

      double valueY = -gray.at<uchar>(r-1, c-1) - 2*gray.at<uchar>(r-1, c) 
      -gray.at<uchar>(r-1, c+1) +gray.at<uchar>(r+1, c-1) 
      +2*gray.at<uchar>(r+1, c) + gray.at<uchar>(r+1, c+1); 

      gradientX.at<double>(r, c) = valueX; 
      gradientY.at<double>(r, c) = valueY; 
    } 
  } 
 
  cv::Mat gradientXX = gradientX.mul(gradientX); 
  cv::Mat gradientYY = gradientY.mul(gradientY); 
  cv::Mat gradientXY = gradientX.mul(gradientY); 
 
  cv::Mat response_values = cv::Mat::zeros(rows, cols, CV_64F); 
  double maxResponse = 0.0; 

  for (int x = 2; x < rows - 2; x++) { 
    for (int y = 2; y < cols - 2; y++) { 
      double Sumxx = 0.0, Sumyy = 0.0, Sumxy = 0.0; 
 
      for (int a = -1; a <= 1; a++) { 
        for (int b = -1; b <= 1; b++) { 
          Sumxx += gradientXX.at<double>(x + a, y + b); 
          Sumyy += gradientYY.at<double>(x + a, y + b); 
          Sumxy += gradientXY.at<double>(x + a, y + b); 
        } 
      } 
 
      double det = (Sumxx * Sumyy) - (Sumxy * Sumxy);
      double trace = Sumxx + Sumyy; 
      double response = det - 0.04 * (trace * trace); 

      response_values.at<double>(x, y) = response; 
      if (response > maxResponse) maxResponse = response; 
    } 
  } 
 
  std::vector<cv::Point> corners; 
  double threshold = threshRatio* maxResponse; 

  for (int x = 2; x < rows - 2; x++) { 
    for (int y = 2; y < cols - 2; y++) { 
     double val = response_values.at<double>(x, y); 
     if (val > threshold) {  
        bool isMax = true; 
        for (int a = -1; a <= 1 && isMax; a++) { 
          for (int b = -1; b <= 1; b++) {
             if (a == 0 && b == 0) continue; 
	     if (response_values.at<double>(x + a, y + b) >= val) { 
  	       isMax = false; 
  	       break; 
	     } 
    	  } 
  	} 
  	if (isMax) corners.emplace_back(y, x); 
      } 
    } 
  } 
  cv::Mat output = image.clone();
 
  for (const auto& pt : corners) { 
    cv::circle(output, pt, 5, cv::Scalar(0, 255, 0), cv::FILLED); 
  }
  return output;
}

// fast corner
cv::Mat FASTCorner(const cv::Mat& image, const int threshold) { 
  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY); 
  int rows = gray.rows; 
  int cols = gray.cols; 

  const int circle[16][2] = { 
	{0, -3}, {1, -3}, {2, -2}, {3, -1}, 
	{3,  0}, {3,  1}, {2,  2}, {1,  3}, 
	{0,  3}, {-1, 3}, {-2, 2}, {-3, 1}, 
	{-3, 0}, {-3,-1}, {-2,-2}, {-1,-3} 
  }; 

  cv::Mat scoreMap = cv::Mat::zeros(rows, cols, CV_32S); 

  for (int x = 3; x < rows - 3; x++) { 
    for (int y = 3; y < cols - 3; y++) { 
      int center_intense = gray.at<uchar>(x, y); 
      int upper = center_intense + threshold; 
      int lower = center_intense - threshold; 
 
      int p1 = gray.at<uchar>(x + circle[0][1],  y + circle[0][0]); 
      int p5 = gray.at<uchar>(x + circle[4][1],  y + circle[4][0]); 
      int p9 = gray.at<uchar>(x + circle[8][1],  y + circle[8][0]); 
      int p13 = gray.at<uchar>(x + circle[12][1], y + circle[12][0]); 

      int brightCount = (p1 > upper) + (p5 > upper) + (p9 > upper) + (p13 > upper); 
      int darkCount = (p1 < lower) + (p5 < lower) + (p9 < lower) + (p13 < lower); 
 
      if (brightCount < 3 && darkCount < 3) continue; 
 
      int states[32]; 
      int cornerScore = 0; 
      for (int i = 0; i < 16; i++) {
        int val = gray.at<uchar>(x + circle[i][1], y + circle[i][0]); 
        if (val > upper) { 
    	  states[i] = states[i + 16] = 1;  // Brighter 
    	  cornerScore += (val - upper); 
  	} 
  	else if (val < lower) { 
    	  states[i] = states[i + 16] = -1; // Darker 
    	  cornerScore += (lower - val); 
  	} 
  	else { 
    	  states[i] = states[i + 16] = 0;  // Similar 
  	} 
      } 

      int maxRun = 0, currentRun = 0, prevState = 0; 
      for (int i = 0; i < 32; i++) { 
  	if (states[i] != 0 && states[i] == prevState) { 
    	  currentRun++; 
    	  if (currentRun > maxRun) maxRun = currentRun; 
  	} 
  	else { 
    	  currentRun = (states[i] != 0) ? 1 : 0; 
    	  prevState = states[i]; 
        } 
      } 
      if (maxRun >= 9) { 
  	scoreMap.at<int>(x, y) = cornerScore; 
      } 
    } 
  } 
   
  std::vector<cv::Point> corners; 
  for (int x = 3; x < rows - 3; x++) { 
    for (int y = 3; y < cols - 3; y++) { 
      int score = scoreMap.at<int>(x, y); 
      if (score == 0) continue; 
      bool isMax = true; 
      for (int a = -1; a <= 1 && isMax; a++) { 
  	for (int b = -1; b <= 1; b++) { 
    	  if (a == 0 && b == 0) continue; 
    	  if (scoreMap.at<int>(x + a, y + b) >= score) { 
	    isMax = false; 
	    break; 
    	  } 
  	} 
      } 
      if (isMax) corners.emplace_back(y, x); 
    } 
  } 
  cv::Mat output = image.clone();
 
  for (const auto& pt : corners) { 
    cv::circle(output, pt, 5, cv::Scalar(0, 255, 0), cv::FILLED); 
  }
  return output;
}

//data embedding
cv::Mat dataEmbedding(const cv::Mat& image, const cv::Mat& watermarkIcon, const double alpha) {  
  cv::Mat grayWatermark; 
  cv::cvtColor(watermarkIcon, grayWatermark, cv::COLOR_BGRA2GRAY); 
  grayWatermark.convertTo(grayWatermark, CV_32F, 1.0/ 255.0); 
 
  cv::Mat tiledWatermark = cv::Mat::zeros(image.size(), CV_32F); 
  for (int y = 0; y < image.rows; y += grayWatermark.rows) { 
    for (int x = 0; x < image.cols; x += grayWatermark.cols) { 
      int copyWidth = std::min(grayWatermark.cols, image.cols - x); 
      int copyHeight = std::min(grayWatermark.rows, image.rows - y); 
      cv::Rect srcRoi(0, 0, copyWidth, copyHeight); 
      cv::Rect dstRoi(x, y, copyWidth, copyHeight); 
      grayWatermark(srcRoi).copyTo(tiledWatermark(dstRoi)); 
    } 
  } 

  tiledWatermark -= cv::mean(tiledWatermark)[0];
 
  cv::RNG rng(42);
  cv::Mat randomCarrier(image.size(), CV_32F); 
  rng.fill(randomCarrier, cv::RNG::UNIFORM, -CV_PI, CV_PI);   

  cv::Mat mPlanes[] = {tiledWatermark, cv::Mat::zeros(tiledWatermark.size(), CV_32F)}; 
  cv::Mat complexM; cv::merge(mPlanes, 2, complexM); 
  cv::Mat cPlanes[] = {randomCarrier, cv::Mat::zeros(randomCarrier.size(), CV_32F)}; 
  cv::Mat complexC; 
  cv::merge(cPlanes, 2, complexC); 

  cv::dft(complexM, complexM); 
  cv::dft(complexC, complexC); 

  cv::Mat convSpectrum; 
  cv::mulSpectrums(complexM, complexC, convSpectrum, 0); 

  cv::Mat spatialWatermark; 
  cv::idft(convSpectrum, spatialWatermark, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT); 

  cv::Scalar mean, stddev;
  cv::meanStdDev(spatialWatermark, mean, stddev);
  if (stddev[0] > 1e-6) {
    spatialWatermark = (spatialWatermark - mean[0]) / stddev[0];
  }

  cv::Mat scaledWatermark = alpha * spatialWatermark; 

  std::vector<cv::Mat> bgrChannels(3); 
  cv::split(image, bgrChannels); 
  std::vector<cv::Mat> watermarkedChannels(3); 

  for (int a = 0; a < 3; a++) { 
    cv::Mat floatChannel;
    bgrChannels[a].convertTo(floatChannel, CV_32F); 
    cv::Mat watermarkedFloat = floatChannel + scaledWatermark; 
    watermarkedFloat.convertTo(watermarkedChannels[a], CV_8U); 
  } 

  cv::Mat output = image.clone(); 
  cv::merge(watermarkedChannels, output); 
  return output; 
}

cv::Mat dataExtraction(const cv::Mat& watermarkedImage, const cv::Size iconSize) {  
  cv::Mat workingImage = watermarkedImage.clone();
  std::vector<cv::Mat> bgrChannels(3); 
  cv::split(workingImage, bgrChannels); 

  cv::Mat grayImage= cv::Mat::zeros(workingImage.size(), CV_32F); 
  for (int i = 0; i < 3; i++) { 
    cv::Mat floatChannel;
    bgrChannels[i].convertTo(floatChannel, CV_32F); 
    grayImage += floatChannel; 
  } 
  grayImage /= 3.0f; 

  cv::RNG rng(42); 
  cv::Mat randomCarrier(workingImage.size(), CV_32F);
  rng.fill(randomCarrier, cv::RNG::UNIFORM, -CV_PI, CV_PI); 

  cv::Mat imgPlanes[] = {grayImage, cv::Mat::zeros(grayImage.size(), CV_32F)}; 
  cv::Mat complexImg; 
  cv::merge(imgPlanes, 2, complexImg); 

  cv::Mat cPlanes[] = {randomCarrier, cv::Mat::zeros(randomCarrier.size(), CV_32F)}; 
  cv::Mat complexC;
  cv::merge(cPlanes, 2, complexC); 

  cv::dft(complexImg, complexImg); 
  cv::dft(complexC, complexC); 

  cv::Mat corrSpectrum; 
  cv::mulSpectrums(complexImg, complexC, corrSpectrum, 0, true); 

  cv::Mat recoveredTiled; 
  cv::idft(corrSpectrum, recoveredTiled, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT); 

  cv::Mat accumulatedIcon = cv::Mat::zeros(iconSize, CV_32F); 
  cv::Mat weightMap = cv::Mat::zeros(iconSize, CV_32F); 

  for (int y = 0; y < recoveredTiled.rows; y += iconSize.height) { 
    for (int x = 0; x < recoveredTiled.cols; x += iconSize.width) { 
      int copyWidth = std::min(iconSize.width, recoveredTiled.cols - x); 
      int copyHeight = std::min(iconSize.height, recoveredTiled.rows - y); 

      cv::Rect srcRoi(x, y, copyWidth, copyHeight); 
      cv::Rect dstRoi(0, 0, copyWidth, copyHeight); 

      accumulatedIcon(dstRoi) += recoveredTiled(srcRoi); 
      weightMap(dstRoi) += 1.0f; 
    } 
  } 

  cv::divide(accumulatedIcon, weightMap, accumulatedIcon); 
  cv::Mat output; 
  cv::normalize(accumulatedIcon, output, 0, 255, cv::NORM_MINMAX, CV_8U); 
  return(output); 
}

}  // namespace photo_booth
