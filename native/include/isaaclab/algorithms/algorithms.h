// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "onnxruntime_cxx_api.h"
#include <iostream>
#include <mutex>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace isaaclab
{

class Algorithms
{
public:
    virtual ~Algorithms() = default;
    virtual std::vector<float> act(std::unordered_map<std::string, std::vector<float>> obs) = 0;

    std::vector<float> get_action()
    {
        std::lock_guard<std::mutex> lock(act_mtx_);
        return action;
    }
    
    std::vector<float> action;
protected:
    std::mutex act_mtx_;
};

class OrtRunner : public Algorithms
{
public:
    OrtRunner(std::string model_path, std::string expected_input = "obs", std::string expected_output = "actions")
    {
        // Init Model
        env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "onnx_model");
        session_options.SetIntraOpNumThreads(1);
        session_options.SetInterOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);

        session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);
        if (session->GetInputCount() != 1) {
            throw std::runtime_error("Policy must have exactly one obs input");
        }

        for (size_t i = 0; i < session->GetInputCount(); ++i) {
            Ort::TypeInfo input_type = session->GetInputTypeInfo(i);
            if (input_type.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("Policy obs input must be float32");
            }
            input_shapes.push_back(input_type.GetTensorTypeAndShapeInfo().GetShape());
            auto input_name = session->GetInputNameAllocated(i, allocator);
            input_name_storage.push_back(input_name.get());
            if (input_name_storage.back() != expected_input) throw std::runtime_error("Unexpected policy input name");
        }

        for (auto& shape : input_shapes) {
            if (shape.size() != 2 || (shape[0] != 1 && shape[0] != -1) || shape[1] <= 0) {
                throw std::runtime_error("Policy requires rank-2 single-frame inputs [1, features]");
            }
            shape[0] = 1;
            size_t size = 1;
            for (const auto& dim : shape) {
                size *= dim;
            }
            input_sizes.push_back(size);
        }

        // Get output shape
        if (session->GetOutputCount() != 1) {
            throw std::runtime_error("Policy must have exactly one action output");
        }
        Ort::TypeInfo output_type = session->GetOutputTypeInfo(0);
        if (output_type.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("Policy actions output must be float32");
        }
        output_shape = output_type.GetTensorTypeAndShapeInfo().GetShape();
        auto output_name = session->GetOutputNameAllocated(0, allocator);
        output_name_storage.push_back(output_name.get());
        if (output_name_storage.back() != expected_output) throw std::runtime_error("Unexpected policy output name");
        if (output_shape.size() != 2 || (output_shape[0] != 1 && output_shape[0] != -1)
            || output_shape[1] != 29) {
            throw std::runtime_error("G1 policy output must have shape [1, 29]");
        }
        for (const auto& name : input_name_storage) input_names.push_back(name.c_str());
        for (const auto& name : output_name_storage) output_names.push_back(name.c_str());

        action.resize(output_shape[1]);
    }

    std::vector<float> act(std::unordered_map<std::string, std::vector<float>> obs)
    {
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

        // make sure all input names are in obs
        for (const auto& name : input_names) {
            if (obs.find(name) == obs.end()) {
                throw std::runtime_error("Input name " + std::string(name) + " not found in observations.");
            }
        }

        // Create input tensors
        std::vector<Ort::Value> input_tensors;
        for(int i(0); i<input_names.size(); ++i)
        {
            const std::string name_str(input_names[i]);
            auto& input_data = obs.at(name_str);
            if (input_data.size() != static_cast<size_t>(input_sizes[i])) {
                throw std::runtime_error("Policy input size mismatch for " + name_str);
            }
            if (!std::all_of(input_data.begin(), input_data.end(),
                             [](float value) { return std::isfinite(value); })) {
                throw std::runtime_error("Non-finite policy observations: " + name_str);
            }
            auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_sizes[i], input_shapes[i].data(), input_shapes[i].size());
            input_tensors.push_back(std::move(input_tensor));
        }

        // Run the model
        auto output_tensor = session->Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(), input_tensors.size(), output_names.data(), 1);

        // Copy output data
        if (!output_tensor.front().IsTensor()
            || output_tensor.front().GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("Policy returned a non-float32 tensor");
        }
        auto floatarr = output_tensor.front().GetTensorMutableData<float>();
        if (output_tensor.front().GetTensorTypeAndShapeInfo().GetElementCount() != 29
            || !std::all_of(floatarr, floatarr + 29,
                            [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("Invalid or non-finite G1 policy actions");
        }
        std::lock_guard<std::mutex> lock(act_mtx_);
        std::memcpy(action.data(), floatarr, output_shape[1] * sizeof(float));
        return action;
    }

private:
    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;

    std::vector<const char*> input_names;
    std::vector<const char*> output_names;
    std::vector<std::string> input_name_storage;
    std::vector<std::string> output_name_storage;

    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<int64_t> input_sizes;
    std::vector<int64_t> output_shape;
};
};
