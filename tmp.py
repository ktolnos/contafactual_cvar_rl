policy_cont_eps = 10000

policy_cont = torch.nn.Linear(s_len, num_actions)
policy_cont_optimizer = torch.optim.Adam(lr=1e-4, params=policy_cont.parameters())

with FreezeParameters([ec_model, env_model]):
    for ep in range(policy_cont_eps):
        finished = False
        cumulative_reward = 0
        state, _ = env.reset()
        state = np.append(state, cumulative_reward)
        state = torch.from_numpy(state).to(torch.float32)
        eff_cont = torch.zeros(s_len+1, dtype=torch.float32)
        while not finished:
            pure_state = state - eff_cont.detach()
            state = pure_state + eff_cont
            if ep == 0 or ep == policy_cont_eps-1:
                 print(pure_state, state)
            logits = policy_cont(state[:-1])
            # if ep == policy_episodes-1:
            action = OneHotDist(logits=logits).mode()
            # else:
            #     action = OneHotDist(logits=logits).sample() # straight through

            # with torch.no_grad():
            xi = torch.cat((state[:-1], action), dim=-1)
            ece_inp = torch.cat((state[:-1], -eff_cont[:-1]), dim=-1)
            eff_cont = eff_cont + ec_model(xi) - env_model(ece_inp)

            action_index = torch.argmax(action.detach()).item()
            new_state, reward, done, truncated, info = env.step(action_index)
            cumulative_reward += reward
            new_state = np.append(new_state, cumulative_reward)
            finished = done or truncated

            state = torch.from_numpy(new_state).to(torch.float32)

            if ep == 0 or ep == policy_cont_eps-1:
                env.render()


        policy_cont_optimizer.zero_grad()
        c_reward = eff_cont[-1]
        loss = -c_reward
        loss.backward()
        policy_cont_optimizer.step()
        if ep%1000 == 0:
            print(ep, c_reward.detach().item())
print("end", c_reward.detach().item())



######################################################################################################################


policy_cont_eps = 1

policy_cont = torch.nn.Linear(s_len, num_actions)
policy_cont_optimizer = torch.optim.Adam(lr=1e-4, params=policy_cont.parameters())

with FreezeParameters([ec_model, env_model]):
    for ep in range(policy_cont_eps):
        finished = False
        cumulative_reward = 0
        state, _ = env.reset()
        state = np.append(state, cumulative_reward)
        state = torch.from_numpy(state).to(torch.float32)
        eff_cont = torch.zeros_like(state)
        while not finished:
            logits = policy_cont(state[:-1])
            # if ep == policy_episodes-1:
            action = OneHotDist(logits=logits).mode()
            # else:
            #     action = OneHotDist(logits=logits).sample() # straight through

            xi = torch.cat((state[:-1], action), dim=-1)
            ece_inp = torch.cat((state[:-1], -eff_cont[:-1]), dim=-1)
            eff_cont = eff_cont + ec_model(xi) - env_model(ece_inp)

            action_index = np.int64(torch.argmax(action).item())
            actual_state, r, done, truncated, _ = env.step(action_index)
            finished = done or truncated
            cumulative_reward += r
            actual_state = np.append(actual_state.copy(), cumulative_reward)
            actual_state = torch.from_numpy(actual_state).to(torch.float32)
            pure_state = actual_state - eff_cont.detach()
            state = eff_cont + pure_state

            if ep==policy_episodes - 1:
                pred_traj = torch.cat((pred_traj, state.detach().unsqueeze(dim=0)), dim=0)
                env.render()

        policy_cont_optimizer.zero_grad()
        c_reward = eff_cont[-1]
        loss = -c_reward
        # loss.backward()
        # policy_cont_optimizer.step()
        # if ep%500 == 0:
        #     print(ep, c_reward.detach().item())
# plt.show()
# print(c_reward)
# print("gt reward=", cumulative_reward)

####################################################################################


policy_cont_eps = 1

policy_cont = torch.nn.Linear(s_len, num_actions)
policy_cont_optimizer = torch.optim.Adam(lr=5e-4, params=policy_cont.parameters())

with FreezeParameters([model, ec_model, env_model]):
    for ep in range(policy_cont_eps):
        finished = False
        cumulative_reward = 0
        state, _ = env.reset()
        state = np.append(state, cumulative_reward)
        state = torch.from_numpy(state).to(torch.float32)
        eff_cont_c = torch.zeros_like(state)
        while not finished:
            logits = policy_cont(state[:-1])
            # if ep == policy_episodes-1:
            action = OneHotDist(logits=logits).mode()
            # else:
            #     action = OneHotDist(logits=logits).sample() # straight through
            ec_inp = torch.cat((state[:-1], action), -1)
            ec = ec_model(ec_inp)
            ece_inp = torch.cat((state[:-1], -eff_cont_c))
            ece = env_model(ece_inp)
            eff_cont_c = eff_cont_c + ec - ece

            action_index = np.int64(torch.argmax(action).item())
            actual_state, r, done, truncated, _ = env.step(action_index)
            finished = done or truncated
            cumulative_reward += r
            actual_state = np.append(actual_state.copy(), cumulative_reward)
            actual_state = torch.from_numpy(actual_state).to(torch.float32)
            pure_state = actual_state - eff_cont_c.detach()
            state = eff_cont_c + pure_state

            if ep==policy_cont_eps - 1:
                env.render()

        policy_cont_optimizer.zero_grad()
        c_reward = state[-1]
        loss = -c_reward
        loss.backward()
        policy_cont_optimizer.step()
        if ep%500 == 0:
            print(ep, c_reward.detach().item())
plt.show()
print(c_reward)
print("gt reward=", cumulative_reward)


#######################################################################################################################

policy_cont_eps = 10000

policy_cont = torch.nn.Linear(s_len, num_actions)
with torch.no_grad():
    policy_cont.weight /= 1000
    policy_cont.bias /= 1000
policy_cont_optimizer = torch.optim.Adam(lr=5e-4, params=policy_cont.parameters())

with FreezeParameters([ideal_model, ec_model, ic_model]):
    for ep in range(policy_cont_eps):
        finished = False
        cumulative_reward = 0
        state, _ = env.reset()
        state = np.append(state, cumulative_reward)
        state = torch.from_numpy(state).to(torch.float32)
        model_state = torch.zeros_like(state)
        cont_state = torch.zeros_like(state)
        observed_states = torch.zeros_like(state, requires_grad=False).unsqueeze(dim=0)
        model_states = torch.zeros_like(observed_states, requires_grad=False)
        cont_states = torch.zeros_like(observed_states, requires_grad=False)
        while not finished:
            logits = policy_cont(state[:-1])
            if ep == policy_cont_eps-1:
                action = OneHotDist(logits=logits).mode()
            else:
                action = OneHotDist(logits=logits).sample() # straight through

            ec_inp = torch.cat((state[:-1], action), -1)
            ec = ec_model(ec_inp)
            # ece_inp = torch.cat((state[:-1], -cont_state[:-1]))
            ece = ic_model(state[:-1] - cont_state[:-1]) - ic_model(state[:-1])
            ec_change = ec - ece
            cont_state = cont_state + ec - ece #+ ic_model(state[:-1])

            # model_change = ideal_model(torch.cat((state[:-1], action), -1))
            # model_state = model_state + model_change



            action_index = np.int64(torch.argmax(action).item())
            actual_state, r, done, truncated, _ = env.step(action_index)
            finished = done or truncated
            cumulative_reward += r
            actual_state = np.append(actual_state.copy(), cumulative_reward)
            actual_state = torch.from_numpy(actual_state).to(torch.float32)

            state_wo_effect = actual_state - cont_state.detach()
            state = state_wo_effect + cont_state

            # state_wo_effect = actual_state - model_state.detach()
            # state = state_wo_effect + model_state


            # observed_states = torch.cat((observed_states, state.detach().unsqueeze(dim=0)), dim=0)
            # model_states = torch.cat((model_states, model_state.detach().unsqueeze(dim=0)), dim=0)
            # cont_states = torch.cat((cont_states, cont_state.detach().unsqueeze(dim=0)), dim=0)

            if ep==policy_cont_eps - 1:
                env.render()


        policy_cont_optimizer.zero_grad()
        c_reward = state[-1]
        loss = -c_reward
        loss.backward()
        policy_cont_optimizer.step()
        if ep%1000 == 0:
            print(ep, c_reward.detach().item())
            # print(policy_cont.weight.grad)
plt.show()
print(c_reward)
print("gt reward=", cumulative_reward)

# plt.plot(model_states[:, 0], model_states[:, 1], '-o')
# plt.plot(cont_states[:, 0], cont_states[:, 1], '-o')
# plt.plot(observed_states[:, 0], observed_states[:, 1], '-o')
show(model_diff=(observed_states - model_states), cont_diff=(observed_states - cont_states))


##########BATCHED OFFLINE##############################


policy_cont_eps = 2000

linear_layer = torch.nn.Linear(s_len, num_actions)
policy_cont = torch.nn.Sequential(
    linear_layer,
    torch.nn.Softmax()
)
# with torch.no_grad():
#     linear_layer.weight /= 1000
#     linear_layer.bias /= 1000
policy_cont_optimizer = torch.optim.Adam(lr=0.01, params=policy_cont.parameters())

with FreezeParameters([model, ideal_model, ec_model, env_model]):
    for ep in range(policy_cont_eps):
        finished = False
        traj = buffer.sample_trajectories(traj_len=env.trajectory_length, batch_size=20)
        t = 0
        state = traj.observations[:, t]
        model_state = torch.zeros_like(state)
        cont_state = torch.zeros_like(state)
        observed_states = torch.zeros_like(state, requires_grad=False).unsqueeze(dim=0)
        model_states = torch.zeros_like(observed_states, requires_grad=False)
        cont_states = torch.zeros_like(observed_states, requires_grad=False)

        while t < env.trajectory_length:
            state_wo_effect = traj.observations[:, t] - cont_state.detach()
            state = state_wo_effect + cont_state

            logits = policy_cont(state[:, :-1])
            action_onehot = torch.nn.functional.one_hot(traj.actions[:, t].to(torch.int64), env.action_space.n).squeeze().to(torch.float32)
            # display(action_onehot.to(torch.float32))
            # display(OneHotDist(logits=logits)._categorical.probs)
            action = OneHotDist(logits=logits).force(value=action_onehot)
            ec_inp = torch.cat((state[:, :-1], action), -1)
            ec = ec_model(ec_inp)
            ece_inp = torch.cat((state[:, :-1], -cont_state[:, :-1]), dim=-1)
            ece = env_model(ece_inp)
            ec_change = ec - ece
            cont_state = cont_state + ec_change

            # model_change = model(torch.cat((state[:-1], action), -1))
            # model_state = model_state + model_change
            t+=1


            # state_wo_effect = actual_state - model_state.detach()
            # state = state_wo_effect + model_state


            # observed_states = torch.cat((observed_states, state.detach().unsqueeze(dim=0)), dim=0)
            # model_states = torch.cat((model_states, model_state.detach().unsqueeze(dim=0)), dim=0)
            # cont_states = torch.cat((cont_states, cont_state.detach().unsqueeze(dim=0)), dim=0)

        policy_cont_optimizer.zero_grad()
        c_reward = state[:, -1]
        loss = -c_reward.sum()
        loss.backward()
        policy_cont_optimizer.step()
        if ep%100 == 0:
            print(ep)
            evaluate_policy(policy_cont, eval_eps=1, sample=False, render=False)
            # print(linear_layer.weight.grad)
plt.show()
print(c_reward)
print("gt reward=", cumulative_reward)

# plt.plot(model_states[:, 0], model_states[:, 1], '-o')
# plt.plot(cont_states[:, 0], cont_states[:, 1], '-o')
# plt.plot(observed_states[:, 0], observed_states[:, 1], '-o')
# show(model_diff=(observed_states - model_states), cont_diff=(observed_states - cont_states))
evaluate_policy(policy_cont, eval_eps=1, sample=False)