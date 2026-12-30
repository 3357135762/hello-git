/*
Analytic initial temperature field for MInDes (optional extension).

This header adds an initial condition T(x, y, 0) = f(x, y) given by a closed-form
expression, which the stock MInDes input format cannot express (the stock
Preprocess.Microstructure.matrix / geometry layers only provide piecewise
constant temperatures).

Installation (header only, no new .cpp file, so no Visual Studio project edit):
  1. copy this file to   <MInDesOSv2>/modules/sim_preprocess/AnalyticTemperature.h
  2. copy cpp_patch/SimPreprocess.h over  <MInDesOSv2>/modules/SimPreprocess.h
  3. rebuild MInDes (Visual Studio: open MInDesOSv2.sln, x64 Release, Build)

Input keys (all optional, type = 0 keeps the stock behaviour):
  Preprocess.AnalyticT.type      : 0 none (default)
                                   1 uniform   T = offset
                                   2 1D sine   T = offset + amplitude * sin(kx * x)
                                   3 1D gauss  T = offset + amplitude * exp(-(x-x0)^2 / (2 sigma^2))
                                   4 2D gauss  T = offset + amplitude * exp(-((x-x0)^2 + (y-y0)^2) / (2 sigma^2))
                                   5 2D mode   T = offset + amplitude * sin(kx * x) * cos(ky * y)
  Preprocess.AnalyticT.offset    : default 0.0
  Preprocess.AnalyticT.amplitude : default 1.0
  Preprocess.AnalyticT.kx, .ky   : wave numbers, physical units (1/length), default 0.0
  Preprocess.AnalyticT.x0, .y0   : centre, physical units, default 0.0
  Preprocess.AnalyticT.sigma     : Gaussian width, physical units, default 1.0

Physical coordinates are x = i * dr, y = j * dr.  The function is applied after
microstructure initialisation and geometry layers, i.e. it overwrites T everywhere.
*/

#pragma once
#include "../Base.h"
#include <cmath>

namespace pf {
	namespace analytic_temperature {

		static void exec_pre(FieldStorage_forPhaseNode& phaseMesh) {
			bool infile_debug = false;
			InputFileReader::get_instance()->read_bool_value("InputFile.debug", infile_debug, false);

			int type = 0;
			InputFileReader::get_instance()->read_int_value("Preprocess.AnalyticT.type", type, infile_debug);
			if (type <= 0)
				return;

			double offset = 0.0;
			double amplitude = 1.0;
			double kx = 0.0;
			double ky = 0.0;
			double x0 = 0.0;
			double y0 = 0.0;
			double sigma = 1.0;
			InputFileReader::get_instance()->read_double_value("Preprocess.AnalyticT.offset", offset, infile_debug);
			InputFileReader::get_instance()->read_double_value("Preprocess.AnalyticT.amplitude", amplitude, infile_debug);
			InputFileReader::get_instance()->read_double_value("Preprocess.AnalyticT.kx", kx, infile_debug);
			InputFileReader::get_instance()->read_double_value("Preprocess.AnalyticT.ky", ky, infile_debug);
			InputFileReader::get_instance()->read_double_value("Preprocess.AnalyticT.x0", x0, infile_debug);
			InputFileReader::get_instance()->read_double_value("Preprocess.AnalyticT.y0", y0, infile_debug);
			InputFileReader::get_instance()->read_double_value("Preprocess.AnalyticT.sigma", sigma, infile_debug);

			if (type >= 3 && type <= 4 && sigma <= 0.0) {
				string error_report = "> error, Preprocess.AnalyticT.sigma must be > 0 for Gaussian initial conditions !\n";
				Solvers::get_instance()->writer.add_string_to_txt_and_screen(error_report, LOG_FILE_NAME);
				std::exit(0);
			}

			const double dr = phaseMesh.dr;
			for (int x = 0; x < phaseMesh.limit_x; x++) {
				const double px = x * dr;
				for (int y = 0; y < phaseMesh.limit_y; y++) {
					const double py = y * dr;
					double T = offset;
					if (type == 1) {
						T = offset;
					}
					else if (type == 2) {
						T = offset + amplitude * std::sin(kx * px);
					}
					else if (type == 3) {
						double dx = px - x0;
						T = offset + amplitude * std::exp(-dx * dx / (2.0 * sigma * sigma));
					}
					else if (type == 4) {
						double dx = px - x0;
						double dy = py - y0;
						T = offset + amplitude * std::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma));
					}
					else if (type == 5) {
						T = offset + amplitude * std::sin(kx * px) * std::cos(ky * py);
					}
					for (int z = 0; z < phaseMesh.limit_z; z++)
						phaseMesh(x, y, z).temperature.T = T;
				}
			}

			stringstream report;
			report << "> MODULE INIT : AnalyticTemperature ( type = " << type
				<< ", offset = " << offset << ", amplitude = " << amplitude
				<< ", kx = " << kx << ", ky = " << ky
				<< ", x0 = " << x0 << ", y0 = " << y0 << ", sigma = " << sigma << " )" << endl;
			Solvers::get_instance()->writer.add_string_to_txt_and_screen(report.str(), LOG_FILE_NAME);
		}

	} // namespace analytic_temperature
} // namespace pf
