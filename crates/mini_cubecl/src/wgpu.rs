use mini_cubecl_ir::ir::{BufferBinding, BuiltIn, Const, Elem, ForLoop, If, IfElse, Instruction, KernelDefinition, Operation, Scope, Type, Variable, VariableKind, Visibility, CubeDim};
use std::fmt::Write;

pub fn compile_to_wgsl(kernel: &KernelDefinition) -> String {
    let compiler = WgslCompiler::new();
    compiler.compile(kernel)
}

struct WgslCompiler {
    buffer: String,
    indent: usize,
}

impl WgslCompiler {
    fn new() -> Self {
        Self {
            buffer: String::new(),
            indent: 0,
        }
    }

    fn compile(mut self, kernel: &KernelDefinition) -> String {
        self.compile_bindings(&kernel.buffers);
        self.compile_workgroup_mem(&kernel.workgroup_mem);

        writeln!(
            self.buffer,
            "@compute @workgroup_size({}, {}, {})",
            kernel.cube_dim.x, kernel.cube_dim.y, kernel.cube_dim.z
        )
        .expect("should be able to write to buffer");

        writeln!(
            self.buffer,
            "fn {}(@builtin(global_invocation_id) global_id: vec3<u32>, \
                @builtin(local_invocation_id) local_id: vec3<u32>, \
                @builtin(workgroup_id) workgroup_id: vec3<u32>, \
                @builtin(num_workgroups) num_workgroups: vec3<u32>, \
                @builtin(local_invocation_index) local_index: u32\
            ) {{",
            kernel.options.kernel_name
        )
        .expect("should be able to write to buffer");

        self.indent += 1;
        self.compile_scope(&kernel.body);
        self.indent -= 1;

        writeln!(self.buffer, "}}").expect("should be able to write to buffer");

        self.buffer
    }

    fn compile_bindings(&mut self, bindings: &[BufferBinding]) {
        for (i, binding) in bindings.iter().enumerate() {
            let visibility = match binding.visibility {
                Visibility::Read => "read",
                Visibility::ReadWrite => "read_write",
            };

            let ty = self.compile_type(&binding.ty);
            let name = format!("data_{}", i);

            writeln!(
                self.buffer,
                "@group(0) @binding({}) var<storage, {}> {}: {};",
                i, visibility, name, ty
            )
            .expect("should be able to write to buffer");
        }
        writeln!(self.buffer).expect("should be able to write to buffer");
    }

    fn compile_workgroup_mem(&mut self, mem: &[(Type, u32)]) {
        for (i, (ty, size)) in mem.iter().enumerate() {
            let ty_str = self.compile_type(ty);
            let name = format!("shared_mem_{}", i);
            writeln!(
                self.buffer,
                "var<workgroup> {}: array<{}, {}>;",
                name, ty_str, size
            ).expect("should be able to write to buffer");
        }
        if !mem.is_empty() { writeln!(self.buffer).expect("should be able to write to buffer"); }
    }

    fn compile_scope(&mut self, scope: &Scope) {
        for instruction in &scope.operations {
            self.compile_instruction(instruction);
        }
    }

    fn compile_instruction(&mut self, instruction: &Instruction) {
        match &instruction.operation {
            Operation::Add { lhs, rhs, out } => {
                let indent = self.indent_str();
                let lhs_expr = self.format_variable_expr(lhs);
                let rhs_expr = self.format_variable_expr(rhs);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: {out_type} = {lhs_expr} + {rhs_expr};"
                )
                .expect("should be able to write to buffer");
            }
            Operation::Sub { lhs, rhs, out } => {
                let indent = self.indent_str();
                let lhs_expr = self.format_variable_expr(lhs);
                let rhs_expr = self.format_variable_expr(rhs);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: {out_type} = {lhs_expr} - {rhs_expr};"
                )
                    .expect("should be able to write to buffer");
            }
            Operation::Mul { lhs, rhs, out } => {
                let indent = self.indent_str();
                let lhs_expr = self.format_variable_expr(lhs);
                let rhs_expr = self.format_variable_expr(rhs);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: {out_type} = {lhs_expr} * {rhs_expr};"
                )
                    .expect("should be able to write to buffer");
            }
            Operation::Div { lhs, rhs, out } => {
                let indent = self.indent_str();
                let lhs_expr = self.format_variable_expr(lhs);
                let rhs_expr = self.format_variable_expr(rhs);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: {out_type} = {lhs_expr} / {rhs_expr};"
                )
                    .expect("should be able to write to buffer");
            }
            Operation::Less { lhs, rhs, out } => {
                let indent = self.indent_str();
                let lhs_expr = self.format_variable_expr(lhs);
                let rhs_expr = self.format_variable_expr(rhs);
                let out_name = self.format_variable_expr(out);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: bool = {lhs_expr} < {rhs_expr};"
                )
                .expect("should be able to write to buffer");
            }
            Operation::LoadConstant { value, out } => {
                let indent = self.indent_str();
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);
                let value_str = self.format_const(value);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: {out_type} = {value_str};"
                )
                .expect("should be able to write to buffer");
            }
            Operation::ReadGlobal { array, index, out } => {
                let indent = self.indent_str();
                let array_name = self.format_variable_expr(array);
                let index_expr = self.format_variable_expr(index);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: {out_type} = {array_name}[{index_expr}];"
                )
                .expect("should be able to write to buffer");
            }
            Operation::WriteGlobal { array, index, value } => {
                let indent = self.indent_str();
                let array_name = self.format_variable_expr(array);
                let index_expr = self.format_variable_expr(index);
                let value_expr = self.format_variable_expr(value);

                writeln!(
                    self.buffer,
                    "{indent}{array_name}[{index_expr}] = {value_expr};"
                )
                .expect("should be able to write to buffer");
            }
            Operation::ReadWorkgroup { array, index, out } => {
                let indent = self.indent_str();
                let array_name = self.format_variable_expr(array);
                let index_expr = self.format_variable_expr(index);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: {out_type} = {array_name}[{index_expr}];"
                )
                    .expect("should be able to write to buffer");
            }
            Operation::WriteWorkgroup { array, index, value } => {
                let indent = self.indent_str();
                let array_name = self.format_variable_expr(array);
                let index_expr = self.format_variable_expr(index);
                let value_expr = self.format_variable_expr(value);

                writeln!(
                    self.buffer,
                    "{indent}{array_name}[{index_expr}] = {value_expr};"
                )
                    .expect("should be able to write to buffer");
            }
            Operation::Extract { vector, index, out } => {
                let indent = self.indent_str();
                let vector_expr = self.format_variable_expr(vector);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);

                if matches!(vector.kind, VariableKind::BuiltIn(_)) {
                    let component = match index {
                        0 => "x",
                        1 => "y",
                        2 => "z",
                        _ => "w",
                    };
                    writeln!(
                        self.buffer,
                        "{indent}let {out_name}: {out_type} = {vector_expr}.{component};"
                    )
                    .expect("should be able to write to buffer");
                } else {
                    writeln!(
                        self.buffer,
                        "{indent}let {out_name}: {out_type} = {vector_expr};"
                    )
                    .expect("should be able to write to buffer");
                }
            }
            Operation::Len { array, out } => {
                let indent = self.indent_str();
                let array_name = self.format_variable_expr(array);
                let out_name = self.format_variable_expr(out);

                writeln!(
                    self.buffer,
                    "{indent}let {out_name}: u32 = arrayLength(&{array_name});"
                )
                .expect("should be able to write to buffer");
            }
            Operation::If(op) => self.compile_if(op),
            Operation::IfElse(op) => self.compile_if_else(op),
            Operation::Loop(scope) => {
                let indent = self.indent_str();
                writeln!(self.buffer, "{indent}loop {{").expect("should be able to write to buffer");
                self.indent += 1;
                self.compile_scope(scope);
                self.indent -= 1;
                writeln!(self.buffer, "{indent}}}").expect("should be able to write to buffer");
            }
            Operation::For(op) => self.compile_for_loop(op),
            Operation::Break => {
                let indent = self.indent_str();
                writeln!(self.buffer, "{indent}break;").expect("should be able to write to buffer");
            }
            Operation::Continue => {
                let indent = self.indent_str();
                writeln!(self.buffer, "{indent}continue;").expect("should be able to write to buffer");
            }
            Operation::Return => {
                let indent = self.indent_str();
                writeln!(self.buffer, "{indent}return;").expect("should be able to write to buffer");
            }
            Operation::ReturnValue { value } => {
                let indent = self.indent_str();
                let value_expr = self.format_variable_expr(value);
                writeln!(self.buffer, "{indent}return {value_expr};")
                    .expect("should be able to write to buffer");
            }
            Operation::WorkgroupBarrier => {
                let indent = self.indent_str();
                writeln!(self.buffer, "{indent}workgroupBarrier();")
                    .expect("should be able to write to buffer");
            }
            Operation::Neg { expr, out } => {
                let indent = self.indent_str();
                let expr_str = self.format_variable_expr(expr);
                let out_name = self.format_variable_expr(out);
                let out_type = self.compile_type(&out.ty);
                writeln!(self.buffer, "{indent}let {out_name}: {out_type} = -{expr_str};")
                    .expect("should be able to write to buffer");
            }
            Operation::Not { expr, out } => {
                let indent = self.indent_str();
                let expr_str = self.format_variable_expr(expr);
                let out_name = self.format_variable_expr(out);
                writeln!(self.buffer, "{indent}let {out_name}: bool = !{expr_str};")
                    .expect("should be able to write to buffer");
            }
            _ => {
                let indent = self.indent_str();
                writeln!(self.buffer, "{indent}// todo: {:?};", instruction.operation)
                    .expect("should be able to write to buffer");
            }
        }
    }

    fn compile_if(&mut self, op: &If) {
        let indent = self.indent_str();
        let cond = self.format_variable_expr(&op.cond);

        writeln!(self.buffer, "{indent}if {cond} {{").expect("should be able to write to buffer");
        self.indent += 1;
        self.compile_scope(&op.scope);
        self.indent -= 1;
        writeln!(self.buffer, "{indent}}}").expect("should be able to write to buffer");
    }

    fn compile_if_else(&mut self, op: &IfElse) {
        let indent = self.indent_str();
        let cond = self.format_variable_expr(&op.cond);

        writeln!(self.buffer, "{indent}if {cond} {{").expect("should be able to write to buffer");
        self.indent += 1;
        self.compile_scope(&op.scope_if);
        self.indent -= 1;
        writeln!(self.buffer, "{indent}}} else {{").expect("should be able to write to buffer");
        self.indent += 1;
        self.compile_scope(&op.scope_else);
        self.indent -= 1;
        writeln!(self.buffer, "{indent}}}").expect("should be able to write to buffer");
    }

    fn indent_str(&self) -> String {
        "\t".repeat(self.indent)
    }

    fn format_variable_expr(&self, variable: &Variable) -> String {
        match variable.kind {
            VariableKind::Local => format!("v{}", variable.id),
            VariableKind::GlobalInputArray(i) => format!("data_{}", i),
            VariableKind::GlobalOutputArray(i) => format!("data_{}", i),
            VariableKind::BuiltIn(b) => match b {
                BuiltIn::GlobalInvocationId => "global_id".to_string(),
                BuiltIn::LocalInvocationId => "local_id".to_string(),
                BuiltIn::WorkgroupId => "workgroup_id".to_string(),
                BuiltIn::NumWorkgroups => "num_workgroups".to_string(),
                BuiltIn::LocalInvocationIndex => "local_index".to_string(),
                BuiltIn::CubeDim => "CUBE_DIM".to_string(), // TODO: should be a uniform
            },
            VariableKind::Workgroup(i) => format!("shared_mem_{}", i),
            VariableKind::Constant => format!("// todo_var_const"),
        }
    }

    fn format_const(&self, val: &Const) -> String {
        match *val {
            Const::F32(v) => {
                let mut s = v.to_string();
                if !s.contains('.') {
                    s.push_str(".0");
                }
                s
            }
            Const::U32(v) => format!("{}u", v),
        }
    }

    fn compile_type(&self, ty: &Type) -> String {
        match ty {
            Type::Scalar(elem) => match elem {
                Elem::F32 => "f32".to_string(),
                Elem::U32 => "u32".to_string(),
            },
            Type::Vector(size, elem) => {
                let elem_str = self.compile_type(&Type::Scalar(*elem));
                format!("vec{}<{}>", size, elem_str)
            }
            Type::Array(elem_ty) => {
                let elem_str = self.compile_type(elem_ty);
                format!("array<{}>", elem_str)
            }
            Type::Bool => "bool".to_string(),
        }
    }

    fn compile_for_loop(&mut self, op: &ForLoop) {
        let indent = self.indent_str();
        let loop_var = self.format_variable_expr(&op.loop_var);
        let start = self.format_variable_expr(&op.start);
        let end = self.format_variable_expr(&op.end);

        writeln!(
            self.buffer,
            "{indent}for (var {loop_var}: u32 = {start}; {loop_var} < {end}; {loop_var} = {loop_var} + 1u) {{"
        )
            .expect("should be able to write to buffer");
        self.indent += 1;
        self.compile_scope(&op.scope);
        self.indent -= 1;
        writeln!(self.buffer, "{indent}}}").expect("should be able to write to buffer");
    }
}